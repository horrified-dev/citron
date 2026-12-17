require 'minitest/autorun'
require_relative '../lib/citron/dflash2'

class DFlash2DecodeTest < Minitest::Test
  END_TOKEN = 99

  # A verifier that accepts what it is told to and records what it commits.
  class Verifier
    attr_reader :position, :committed
    def initialize = (@position, @committed = 10, [])
    def verify(block, minimum_keep:) = (@block = block)
    def commit(count, defer:)
      @committed.concat(@block.first(count))
      @position += count
    end
  end

  class Drafter
    def initialize(rounds) = @rounds = rounds
    def propose(*) = @rounds.shift.map { |id| [id,{id=>1.0}] }
    def inject(*, **) = nil
    def flush_injection = nil
  end

  # Decode with a drafter that proposes `rounds`, of which the verifier accepts
  # `good` tokens each time and then samples `following`.
  def decode(rounds, good, following, limit: 100)
    verifier = Verifier.new
    sampling = Object.new
    sampling.define_singleton_method(:after_token) { |_| self }
    emitted = []
    accept = ->(_proposals, _rows, kept, _rng) { [good.shift, following.shift, kept] }
    Citron::Vocab.stub(:eog?, ->(_, id) { id == END_TOKEN }) do
      Citron::DFlash2.stub(:accept, accept) do
        Citron::DFlash2.decode(verifier, Drafter.new(rounds), nil, 1, limit, 1000, 8, sampling, nil, nil, 0.35, nil) { |id| emitted << id }
      end
    end
    [emitted, verifier.committed]
  end

  def test_rows_accepted_after_the_end_token_are_not_committed
    # The drafter guessed the end and the start of the next turn, and all of it was accepted.
    emitted, committed = decode([[2,3,END_TOKEN,4,5]], [5], [6])
    assert_equal [1,2,3], emitted
    assert_equal [1,2,3], committed
  end

  def test_a_reply_that_ends_between_rounds_or_goes_on_commits_what_was_accepted
    emitted, committed = decode([[2,3,4],[6,7]], [2,2], [5,END_TOKEN])
    assert_equal [1,2,3,5,6,7], emitted
    assert_equal [1,2,3,5,6,7], committed
    # An end token that was proposed and not accepted ends nothing.
    emitted, committed = decode([[2,END_TOKEN,4],[]], [1,0], [3,END_TOKEN])
    assert_equal [1,2,3], emitted
    assert_equal [1,2,3], committed
  end
end
