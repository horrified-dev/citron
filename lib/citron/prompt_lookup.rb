# frozen_string_literal: true

module Citron
  # Drafts from the conversation itself. When the end of the reply repeats an
  # earlier passage (an edit of code that the prompt holds, a quotation, a
  # list that goes on as it began), the tokens that followed that passage are
  # likely to follow again, and they cost nothing to propose. The target
  # checks them like any other draft, so the output keeps its distribution:
  # a proposal that is certain of its token is accepted with the probability
  # the target gives that token.
  #
  # A copy is not always the better draft. Every class of match, by its
  # length, keeps the tokens and the seconds of its rounds, and drafts only
  # while that rate is no worse than the drafter's own.
  #
  # A long match is likely to go on for long. The target then checks a wider
  # draft than a drafter's in one round, and such rounds are a class of
  # their own.
  class PromptLookup
    # Tokens that an indexed passage shares with the end of the reply.
    KEY = 3
    # How far back a match is measured, and how many passages a key keeps.
    REACH = 24
    KEPT = 4
    # The shortest match of each class, and the accepted tokens that a class
    # is credited with until its rounds have been measured.
    CLASSES = [3,6,12].freeze
    PRIOR = [1.0,3.0,5.0].freeze
    # The class of the wide drafts, which only the longest matches offer.
    WIDE = CLASSES.size
    # How much of the longest matches' record of accepted and refused tokens
    # a round leaves to the next, and that record before any round.
    HOLD = 0.9
    RECORD = [7.0,0.5].freeze
    # A class that does not pay is tried again once in this many matches.
    RETRY = 24
    WEIGHT = 0.2
    attr_reader :rounds, :wide_rounds, :proposed, :accepted

    # The lookup of a prompt for a model of `vocabulary` tokens, or nil when
    # CITRON_PROMPT_LOOKUP=off leaves every round to the drafter.
    def self.open(ids, vocab, vocabulary)
      return if ENV['CITRON_PROMPT_LOOKUP'] == 'off'
      new(ids) { |id| id >= vocabulary || Vocab.eog?(vocab,id) }
    end

    # `stop` tells the tokens that no draft may hold, such as the end of a
    # turn or the slot of an image patch.
    def initialize(ids = [], &stop)
      @stop = stop
      @tokens = []
      @index = {}
      @tokens_per = PRIOR.map { |n| 1+n } << nil
      @seconds_per = Array.new(CLASSES.size+1)
      @waited = Array.new(CLASSES.size+1,0)
      @rounds = @wide_rounds = @proposed = @accepted = 0
      @taken, @refused = RECORD
      ids.each { |id| push(id) }
    end

    def size = @tokens.size

    # This lookup once it holds `ids`, or nil when they do not go on from
    # its tokens. A conversation's next request does, with the last reply
    # and a new turn, and then only those are indexed.
    def continue(ids)
      held = @tokens.size
      return unless ids.size >= held && ids.first(held) == @tokens
      ids.drop(held).each { |id| push(id) }
      self
    end

    def push(id)
      @tokens << id
      n = @tokens.size
      return if n < KEY
      passages = (@index[key(n)] ||= [])
      passages << n
      passages.shift if passages.size > KEPT
    end

    # Where the longest earlier passage that ends like the reply goes on, and
    # how many tokens the two share. Of equal ones, the most recent.
    def match
      n = @tokens.size
      return if n < KEY
      best = shared = nil
      @index[key(n)]&.reverse_each do |start|
        next if start == n
        length = 0
        length += 1 while length < REACH && length < start && @tokens[start-1-length] == @tokens[n-1-length]
        best, shared = start, length if length >= KEY && (shared.nil? || length > shared)
      end
      [best,shared] if best
    end

    # Up to `count` tokens to draft after the last one, or nil. Where a match
    # of the longest class goes on for `wide` tokens, all of those, as long
    # as such rounds emit tokens no slower than the others.
    def propose(count, wide: nil)
      start, shared = match
      return unless start
      kind = CLASSES.rindex { |length| shared >= length }
      unless pays?(kind)
        @waited[kind] += 1
        return unless (@waited[kind] % RETRY).zero?
      end
      if wide && wide > count && kind == CLASSES.size-1 && (ids = passage(start,wide)).size == wide && wide_pays?(count,wide)
        @kind = WIDE
        return ids
      end
      ids = passage(start,count)
      return if ids.empty?
      @kind = kind
      ids
    end

    # A round that drafted from here accepted this many of its tokens.
    def observe(accepted, proposed, seconds)
      @rounds += 1
      @proposed += proposed
      @accepted += accepted
      @tokens_per[@kind] = mix(@tokens_per[@kind],1+accepted)
      # One round that waited on something else does not describe the others.
      @seconds_per[@kind] = mix(@seconds_per[@kind],[seconds,2*(@seconds_per[@kind] || seconds)].min)
      @wide_rounds += 1 if @kind == WIDE
      return if @kind < CLASSES.size-1
      @taken = HOLD*@taken+accepted
      @refused = HOLD*@refused+(accepted < proposed ? 1 : 0)
    end

    # A round that the drafter proposed, which the classes are held against.
    def observe_drafter(accepted, seconds)
      @drafter_tokens = mix(@drafter_tokens,1+accepted)
      @drafter_seconds = mix(@drafter_seconds,seconds)
    end

    private

    # Token IDs take 18 bits. A larger one, the slot of an image patch, only
    # makes keys collide, and `match` compares the tokens themselves.
    def key(n) = (@tokens[n-3] << 36) ^ (@tokens[n-2] << 18) ^ @tokens[n-1]

    def mix(old, value) = old ? (1-WEIGHT)*old+WEIGHT*value : value.to_f

    # Up to `count` tokens from `start`, ending before one that no draft may hold.
    def passage(start, count)
      ids = @tokens[start,count]
      cut = @stop && ids.index(&@stop)
      cut ? ids.first(cut) : ids
    end

    def pays?(kind)
      return true unless @drafter_tokens
      @tokens_per[kind]/(@seconds_per[kind] || @drafter_seconds) >= @drafter_tokens/@drafter_seconds
    end

    # The tokens that a round of `count` copied ones is expected to emit: the
    # anchor, and each copy while those before it were accepted. Both widths
    # copy from the same passages, so they share the record of how often a
    # copied token was taken.
    def expected(count)
      p = @taken/(@taken+@refused)
      p < 1 ? (1-p**(count+1))/(1-p) : count+1.0
    end

    # A wide round takes longer than one of the usual width, by how much
    # depends on the model and on where its experts are. The longest class is
    # timed at the usual width first, then wide, and from then on drafts at
    # the width that is expected to emit tokens faster. Once in RETRY rounds
    # it takes the other, which keeps both times current.
    def wide_pays?(count, wide)
      return false if ENV['CITRON_PROMPT_LOOKUP'] == 'narrow'
      long = CLASSES.size-1
      return false unless @seconds_per[long]
      return true unless @seconds_per[WIDE]
      better = expected(wide)/@seconds_per[WIDE] >= expected(count)/@seconds_per[long]
      @waited[WIDE] += 1
      (@waited[WIDE] % RETRY).zero? ? !better : better
    end
  end
end
