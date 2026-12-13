require 'minitest/autorun'
require_relative '../lib/citron/qwen4_mtp'

class MtpTest < Minitest::Test
  include Citron

  # Candidates after each token. Token 11 leaves three equally likely ones.
  ROWS = {
    7 => [[11,5.0],[12,0.0]],
    11 => [[21,1.0],[22,1.0],[23,1.0]],
    21 => [[31,9.0],[32,0.0]]
  }.freeze

  class Verifier
    attr_reader :steps

    def initialize = @steps = []

    def draft(id,position)
      @steps << [id,position]
      pairs = ROWS.fetch(id)
      pairs += Array.new(Citron::MTP::CANDIDATES-pairs.size) { |i| [1000+i,-30.0] }
      pairs.flatten.pack('L<e'*Citron::MTP::CANDIDATES)
    end
  end

  def sampling = Sampling.new(temperature:0)

  def test_drafts_until_the_whole_draft_is_unlikely
    verifier = Verifier.new
    proposals = MTP::Drafter.new(verifier).propose(100,7,8,sampling,Random.new(1),0.0)
    # Token 21 is one of three equal candidates; nothing is drafted after it.
    assert_equal [11,21], proposals.map(&:first)
    assert_equal({11=>1.0}, proposals.first.last)
    # Each step feeds the previous proposal at the next position.
    assert_equal [[7,100],[11,101]], verifier.steps
  end

  def test_a_token_below_the_confidence_cutoff_ends_the_draft
    verifier = Verifier.new
    proposals = MTP::Drafter.new(verifier).propose(100,7,8,sampling,Random.new(1),0.5)
    assert_equal [11], proposals.map(&:first)
  end

  def test_the_window_bounds_the_draft
    verifier = Verifier.new
    proposals = MTP::Drafter.new(verifier).propose(5,7,2,sampling,Random.new(1),0.0)
    assert_equal [11], proposals.map(&:first)
    assert_equal [[7,5]], verifier.steps
  end

  def test_sampled_drafts_keep_their_proposal_distribution
    verifier = Verifier.new
    proposals = MTP::Drafter.new(verifier).propose(0,21,2,Sampling.new(temperature:1.0),Random.new(3),0.0)
    id,q = proposals.first
    assert_includes q.keys, id
    assert_in_delta 1.0, q.values.sum, 1e-9
  end

  def test_a_trunk_only_file_has_no_block
    target = Struct.new(:path,:metadata,:tensors).new('target.gguf',
      {'qwen4exp.block_count'=>41,'qwen4exp.nextn_predict_layers'=>1},{'blk.39.attn_q.weight'=>1})
    error = assert_raises(ArgumentError) { MTP.model(target) }
    assert_match(/no MTP block/, error.message)
  end

  def test_the_block_reads_the_targets_geometry
    meta = {'qwen4exp.block_count'=>41,'qwen4exp.nextn_predict_layers'=>1}
    MTP::GEOMETRY.each { |key| meta["qwen4exp.#{key}"] = 1 }
    tensors = {'blk.40.nextn.eh_proj.weight'=>1,'blk.40.attn_q.weight'=>2,'blk.39.attn_q.weight'=>3,'output.weight'=>4}
    target = Struct.new(:path,:metadata,:tensors).new('target.gguf',meta,tensors)
    model = MTP.model(target)
    assert_equal %w[blk.40.nextn.eh_proj.weight blk.40.attn_q.weight], model.tensors.keys
    assert_same meta, model.metadata
    assert_equal 40, MTP.layer(target)
  end
end
