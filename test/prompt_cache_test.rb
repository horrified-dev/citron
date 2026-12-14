require 'minitest/autorun'
require 'tmpdir'
require_relative '../lib/citron/prompt_cache'

class PromptCacheTest < Minitest::Test
  # Model the distinction between position-indexed attention rows and recurrent
  # state, which can rewind only to a saved boundary.
  class Target
    attr_reader :tokens
    attr_accessor :sampling
    def initialize
      @tokens, @rows = [], []
    end
    def position = @tokens.size
    def state_bytes = 16
    def kv_bytes(n) = 8*n
    def snapshot = position
    def rewind(n,state)
      raise 'wrong checkpoint' unless (state || 0) == n
      @tokens.slice!(n..)
      raise 'wrong attention rows' unless @rows.first(n) == @tokens
    end
    def prefill(ids,_ahead=[])
      n = position
      @rows[n,ids.size] = ids
      @tokens.concat(ids)
      yield n,ids.size
    end
    def transfer_kv(n, data=nil)
      if data
        @rows = data.first(n)
      else
        @rows.first(n)
      end
    end
  end

  def setup
    @sampling = Citron::Sampling.new
  end

  def with_cache(sessions: 4, ram_mib: 8192, store: nil, capacity: 32768)
    cache = Citron::PromptCache.new(nil,nil,capacity,sessions:sessions,ram_mib:ram_mib,store:store)
    @opens = 0
    open = lambda do |*, **, &ready|
      @opens += 1
      ready.call(@target = Target.new)
    end
    Citron::Qwen4Verifier.stub(:open, open) { yield cache }
  ensure
    cache.close
  end

  def warm(cache, ids, key=nil, reuse:true, marks:[])
    cache.generate(ids,0,sampling:@sampling,seed:1,reuse:reuse,key:key,marks:marks)
    cache.cached_tokens
  end

  def points(cache) = cache.instance_variable_get(:@checkpoints).keys.sort

  def test_four_sessions_restore_exact_rows_and_evict_the_least_recently_used
    with_cache do |cache|
      %w[A B C D].each { |k| assert_equal 0,warm(cache,[1,k,3],k) }
      assert_equal 2,warm(cache,[1,'A',9],'A')
      assert_equal 0,warm(cache,[1,'E',3],'E')
      assert_equal 2,warm(cache,[1,'C',3],'C')
      assert_equal 0,warm(cache,[1,'B',3],'B')
    end
  end

  def test_branch_uses_valid_checkpoint_and_discards_abandoned_suffix
    with_cache do |cache|
      ids = (0...17000).to_a
      assert_equal 0,warm(cache,ids)
      edit = ids.dup
      edit[12000] = -1
      assert_equal 8192,warm(cache,edit)
      assert_equal edit.size-1,warm(cache,edit)
      assert_equal 0,warm(cache,edit,reuse:false)
    end
  end

  def test_a_marked_end_of_the_instructions_starts_every_later_conversation
    with_cache do |cache|
      system = (0...5592).to_a
      assert_equal 0,warm(cache,system+[:a]*900,marks:[5592])
      assert_includes points(cache),5592
      # The mark is kept while the conversation grows past later checkpoints.
      assert_equal 6491,warm(cache,system+[:a]*20000,marks:[5592])
      assert_includes points(cache),5592
      assert_equal 5592,warm(cache,system+[:b]*300,marks:[5592])
      assert_equal 5592,warm(cache,system+[:c]*300,marks:[5592])
      # The first conversation was parked whole and returns whole.
      assert_equal 25591,warm(cache,system+[:a]*20000+[:d],marks:[5592])
    end
  end

  def test_conversations_that_part_twice_at_one_place_leave_a_branch_there
    with_cache do |cache|
      system = (0...3000).to_a
      assert_equal 0,warm(cache,system+[:a]*500)
      assert_equal 0,warm(cache,system+[:b]*500)
      assert_equal [3000,3499],points(cache)
      assert_equal 3000,warm(cache,system+[:c]*500)
      assert_equal 3000,warm(cache,system+[:d]*9000)
      assert_equal [3000,8192,11999],points(cache)
    end
  end

  def test_a_conversation_whose_last_answer_is_told_differently_leaves_no_branch
    with_cache do |cache|
      prompt = (0...2000).to_a
      assert_equal 0,warm(cache,prompt)
      # The answer as generated, then as the client sends it back.
      @target.tokens.concat([1999]+[:said]*600)
      assert_equal 1999,warm(cache,prompt+[:said]*400+[:told]*300)
      assert_equal [2699],points(cache)
    end
  end

  def test_branches_serve_another_identity_and_only_the_last_few_are_kept
    with_cache do |cache|
      system = (0...1000).to_a
      assert_equal 0,warm(cache,system+[:a]*500,'A',marks:[1000])
      assert_equal 1000,warm(cache,system+[:b]*500,'B',marks:[1000])
      assert_equal 1499,warm(cache,system+[:a]*500+[:a],'A',marks:[1000])
      # A short mark is not worth a batch of its own.
      assert_equal 0,warm(cache,[:x]*100+[:y]*500,'C',marks:[100])
      assert_equal [599],points(cache)
      (1..5).each { |i| assert_equal 0,warm(cache,[i]*(300*i)+[:z]*400,"K#{i}",marks:[300*i]) }
      kept = cache.instance_variable_get(:@branches)
      assert_equal [1500],kept
      assert_operator cache.instance_variable_get(:@parked).flat_map(&:branches).uniq.size, :<=, 5
    end
  end

  def test_a_cache_file_returns_the_sessions_to_the_next_run_of_the_same_graphs
    Dir.mktmpdir do |dir|
      store = File.join(dir,'cache','sessions')
      system = (0...1000).to_a
      capture_io do
        with_cache(store:store) do |cache|
          assert_equal 0,warm(cache,system+[:a]*3000,marks:[1000])
          assert_equal 1000,warm(cache,system+[:b]*9000,marks:[1000])
        end
        assert_equal 0o600,File.stat(store).mode & 0o777
        with_cache(store:store) do |cache|
          # Whole sessions return, and so do their branches and checkpoints.
          assert_equal 9999,warm(cache,system+[:b]*9000+[:b],marks:[1000])
          assert_equal 3999,warm(cache,system+[:a]*3000+[:a],marks:[1000])
          assert_equal 1000,warm(cache,system+[:c]*500,marks:[1000])
          edit = system+[:b]*9000
          edit[8500] = :edit
          assert_equal 8192,warm(cache,edit,marks:[1000])
        end
        # Other graphs lay their states out differently.
        with_cache(store:store,capacity:65536) { |cache| assert_equal 0,warm(cache,system+[:b]*9000+[:b],marks:[1000]) }
        File.write(store,'not a cache file')
        with_cache(store:store) { |cache| assert_equal 0,warm(cache,system+[:a]*500,marks:[1000]) }
      end
    end
  end

  def test_zero_host_budget_retains_only_live_state
    with_cache(ram_mib:0) do |cache|
      assert_equal 0,warm(cache,[1,2,3],'A')
      assert_equal 2,warm(cache,[1,2,3,4],'A')
      assert_equal 0,warm(cache,[1,2,3],'B')
      assert_equal 0,warm(cache,[1,2,3],'A')
    end
  end

  def test_parked_sessions_share_one_host_budget
    with_cache(ram_mib:1) do |cache|
      ids = Array.new(27000,7)
      %w[A B C D].each { |key| assert_equal 0,warm(cache,ids,key) }
      assert_equal ids.size-1,warm(cache,ids,'C')
      assert_equal 0,warm(cache,ids,'A')
    end
  end

  def test_automatic_restore_and_a_request_with_other_sampling
    with_cache do |cache|
      assert_equal 0,warm(cache,[1,2,3,4])
      assert_equal 0,warm(cache,[5,6,7,8])
      assert_equal 3,warm(cache,[1,2,3,9])
      assert_same @sampling,@target.sampling
      @sampling = Citron::Sampling.new(temperature:0.5,top_k:4,presence_penalty:1.5)
      assert_equal 3,warm(cache,[1,2,3,4])
      # The loaded graphs serve the new settings.
      assert_equal 1,@opens
      assert_same @sampling,@target.sampling
    end
  end
end
