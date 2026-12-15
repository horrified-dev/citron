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
    # A class that does not pay is tried again once in this many matches.
    RETRY = 24
    WEIGHT = 0.2
    attr_reader :rounds, :proposed, :accepted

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
      @tokens_per = PRIOR.map { |n| 1+n }
      @seconds_per = Array.new(CLASSES.size)
      @waited = Array.new(CLASSES.size,0)
      @rounds = @proposed = @accepted = 0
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

    # Up to `count` tokens to draft after the last one, or nil.
    def propose(count)
      start, shared = match
      return unless start
      kind = CLASSES.rindex { |length| shared >= length }
      unless pays?(kind)
        @waited[kind] += 1
        return unless (@waited[kind] % RETRY).zero?
      end
      ids = @tokens[start,count]
      cut = @stop && ids.index(&@stop)
      ids = ids.first(cut) if cut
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
      @seconds_per[@kind] = mix(@seconds_per[@kind],seconds)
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

    def pays?(kind)
      return true unless @drafter_tokens
      @tokens_per[kind]/(@seconds_per[kind] || @drafter_seconds) >= @drafter_tokens/@drafter_seconds
    end
  end
end
