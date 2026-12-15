# frozen_string_literal: true

require 'minitest/autorun'
require 'citron/prompt_lookup'

class PromptLookupTest < Minitest::Test
  Lookup = Citron::PromptLookup

  def test_nothing_is_drafted_until_the_reply_repeats_three_tokens
    lookup = Lookup.new([1,2,3,4,5,6,7,8])
    assert_nil lookup.propose(7)
    [9,2,3].each { |id| lookup.push(id) }
    assert_nil lookup.propose(7)
    lookup.push(4)
    assert_equal [5,6,7,8,9,2,3], lookup.propose(7)
  end

  def test_the_longest_passage_wins_and_then_the_most_recent
    # The first passage shares four tokens with the end, the second three.
    lookup = Lookup.new([7,1,2,3,40, 8,1,2,3,50, 7,1,2,3])
    assert_equal [4,4], lookup.match
    assert_equal [40], lookup.propose(1)
    # Both share three.
    lookup = Lookup.new([9,1,2,3,40, 8,1,2,3,50, 7,1,2,3])
    assert_equal [9,3], lookup.match
    assert_equal [50], lookup.propose(1)
  end

  def test_a_draft_ends_before_a_token_that_may_not_be_drafted
    lookup = Lookup.new([1,2,3,4,99,5, 1,2,3]) { |id| id == 99 }
    assert_equal [4], lookup.propose(7)
    lookup = Lookup.new([1,2,3,99,5, 1,2,3]) { |id| id == 99 }
    assert_nil lookup.propose(7)
  end

  def test_the_next_request_of_a_conversation_keeps_the_index
    lookup = Lookup.new([1,2,3,4,5])
    [6,7].each { |id| lookup.push(id) }
    assert_same lookup, lookup.continue([1,2,3,4,5,6,7,8,1,2,3])
    assert_equal 11, lookup.size
    assert_equal [4,5,6,7], lookup.propose(4)
    # Another conversation, or a reply that the client changed, starts anew.
    assert_nil lookup.continue([1,2,3,4,5,9,9])
    assert_nil lookup.continue([1,2,3])
  end

  def test_a_run_of_one_token_goes_on
    lookup = Lookup.new([5,5,5,5])
    assert_equal [5], lookup.propose(7)
  end

  def test_large_ids_only_collide
    slot = (1 << 18)+2
    lookup = Lookup.new([slot,1,2,7, 2,1,2])
    assert_nil lookup.match
  end

  # A class of match drafts while its tokens a second are no worse than the
  # drafter's, and is tried again now and then.
  def test_a_class_that_does_not_pay_sits_out
    ids = [1,2,3,4,5,6,7,8, 1,2,3]
    lookup = Lookup.new(ids)
    lookup.observe_drafter(3,0.030)
    # Short matches are credited with one accepted token: 2 tokens a round against 4.
    assert_nil lookup.propose(7)
    long = Lookup.new((1..20).to_a+(1..12).to_a)
    long.observe_drafter(3,0.030)
    assert_equal (13..19).to_a, long.propose(7)
    8.times { long.observe(0,7,0.030); long.propose(7) }
    assert_nil long.propose(7)
    drafted = Lookup::RETRY.times.count { long.propose(7) }
    assert_equal 1, drafted
  end

  def test_rounds_that_are_accepted_keep_a_class_drafting
    lookup = Lookup.new((1..20).to_a+(1..4).to_a)
    lookup.observe_drafter(2,0.030)
    # Four shared tokens are a short match, which waits for its trial.
    assert_nil lookup.propose(7)
    trials = (Lookup::RETRY-1).times.filter_map { lookup.propose(7) }
    assert_equal [(5..11).to_a], trials
    6.times { lookup.observe(7,7,0.028) }
    assert_equal (5..11).to_a, lookup.propose(7)
    assert_equal [6,42,42], [lookup.rounds,lookup.proposed,lookup.accepted]
  end

  # A reply that goes over a passage of sixty tokens again, sixteen in.
  def copying
    passage = (100...160).to_a
    Lookup.new(passage+[1,2,3]+passage.first(16))
  end

  # A long match is timed at the usual width, then wide, and from then on
  # drafts at the width that is expected to emit more tokens a second.
  def test_a_long_match_drafts_wide_once_both_widths_are_timed
    lookup = copying
    assert_equal (116...123).to_a, lookup.propose(7,wide:15)
    lookup.observe(7,7,0.020)
    assert_equal (116...131).to_a, lookup.propose(7,wide:15)
    lookup.observe(15,15,0.032)
    assert_equal 1, lookup.wide_rounds
    # Sixteen tokens in 32 ms against eight in 20.
    3.times do
      assert_equal 15, lookup.propose(7,wide:15).size
      lookup.observe(15,15,0.032)
    end
    assert_equal 4, lookup.wide_rounds
  end

  def test_a_wide_round_that_takes_twice_as_long_does_not_pay
    lookup = copying
    lookup.propose(7,wide:15)
    lookup.observe(7,7,0.020)
    lookup.propose(7,wide:15)
    lookup.observe(15,15,0.045)
    assert_equal 7, lookup.propose(7,wide:15).size
  end

  # Both widths copy from the same passages: once their tokens are refused,
  # the longer round is the one that loses more.
  def test_refused_copies_narrow_the_draft
    lookup = copying
    lookup.propose(7,wide:15)
    lookup.observe(7,7,0.020)
    lookup.propose(7,wide:15)
    lookup.observe(15,15,0.032)
    widths = 6.times.map do
      ids = lookup.propose(7,wide:15)
      lookup.observe(1,ids.size,ids.size == 15 ? 0.032 : 0.020)
      ids.size
    end
    assert_equal 15, widths.first
    assert_equal 7, widths.last
    assert_equal widths.sort.reverse, widths
  end

  def test_a_passage_that_ends_sooner_is_drafted_at_the_usual_width
    passage = (100...130).to_a
    lookup = Lookup.new(passage+[1,2,3]+passage.first(16)) { |id| id == 1 }
    lookup.propose(7,wide:15)
    lookup.observe(7,7,0.020)
    # Fourteen tokens remain before one that no draft may hold.
    assert_equal (116...123).to_a, lookup.propose(7,wide:15)
    # A match of fewer than twelve tokens is not long.
    lookup = Lookup.new((100...160).to_a+[1,2,3]+(100...108).to_a)
    lookup.propose(7,wide:15)
    lookup.observe(7,7,0.020)
    assert_equal 7, lookup.propose(7,wide:15).size
  end
end
