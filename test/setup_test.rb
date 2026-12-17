require 'minitest/autorun'
require 'socket'
require 'stringio'
require 'tmpdir'
require_relative '../lib/citron/setup'

class SetupTest < Minitest::Test
  Setup = Citron::Setup

  def model(own_table: true, dir: '/data/models')
    table = Setup::Table.new(path: "#{dir}/#{own_table ? 'Qwen4-35B-A3B-UD-IQ3_XXS' : 'Other'}-00002-of-00002.gguf",
                             type: own_table ? 'IQ4_NL' : 'Q8_0', bytes: 10 << 30, own: own_table)
    Setup::Model.new(path: "#{dir}/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", name: 'Qwen4-35B-A3B-UD-IQ3_XXS', bytes: 16 << 30,
                     context: 1_048_576, table: table.path, shard: table.path, tables: [table], mtp: true, layers: 40, experts: 256)
  end

  def test_the_script_is_named_after_the_model
    assert_equal 'run_qwen4_35b_a3b_ud_iq3_xxs.sh', Setup.script_name('Qwen4-35B-A3B-UD-IQ3_XXS')
    assert_equal 'run_a_b.sh', Setup.script_name('--A  b--')
  end

  def test_numbers_and_paths_are_written_for_people_and_for_the_shell
    assert_equal '1,048,576', Setup.commas(1_048_576)
    assert_equal '999', Setup.commas(999)
    assert_equal '"exp/draft.gguf"', Setup.shell(File.join(Setup::ROOT, 'exp/draft.gguf'))
    assert_equal '"$HOME/models/a b.gguf"', Setup.shell(File.join(Dir.home, 'models/a b.gguf'))
    assert_equal '"/srv/odd\\$name\\".gguf"', Setup.shell('/srv/odd$name".gguf')
  end

  def test_a_log_gives_the_error_that_was_raised
    log = <<~LOG
      WARNING: radv is not a conformant Vulkan implementation, testing use only.
      /src/lib/citron/expert_offload.rb:59:in 'Citron::ExpertOffload.assign': the graphs need 3.214 GiB more device memory than the board has free (RuntimeError)
      \tfrom /src/lib/citron/expert_offload.rb:42:in 'Citron::ExpertOffload.plan'
    LOG
    assert_equal 'the graphs need 3.214 GiB more device memory than the board has free', Setup.reason(log)
    assert_equal 'draft file not found', Setup.reason("ggml_vulkan: Found 1 Vulkan devices:\ndraft file not found\n")
    assert_equal 'no message', Setup.reason('')
    served = "citron chatcmpl-1: prefill 5 tokens\nciton: x\ncitron: /src/lib/citron/qwen4.rb:7:in 'block in Citron::Qwen4#run': Vulkan returned -2 (RuntimeError)\n\tfrom /src/a.rb:1:in 'x'\n"
    assert_equal 'Vulkan returned -2', Setup.raised(served)
    assert_nil Setup.raised("citron chatcmpl-1: prefill 5 tokens (1.00 tok/s), 0 cached; decode 2 tokens (3.00 tok/s)\n")
  end

  # Six pages with the board stubbed: a context that does not fit sends the
  # user back to page two, and the second attempt ends in a script.
  def test_the_pages_lead_to_a_script_and_recover_from_a_context_that_does_not_fit
    mtp = Setup::Drafter.new(:mtp, '/data/mtp.gguf', 'MTP block mtp.gguf')
    none = Setup::Drafter.new(:none, nil, 'no drafter')
    trial = lambda do |config, usage: nil, &block|
      block&.call
      next Setup::Result.new(config.drafter, nil, nil, nil, 'the graphs need 13.900 GiB more device memory than the board has free') if config.context > 262_144
      Setup::Result.new(config.drafter, config.drafter.path ? 90.0 : 70.0, [['code', 99.0]], nil, nil)
    end
    answers = ['1', '6', '1',       # model, the 1M context, no images
               '1',                 # nothing ran: choose another context
               '2', '1',            # 262K, no images
               '', '',              # the fastest drafter; nothing to map
               '', 'n'].join("\n") + "\n"
    output = StringIO.new
    Dir.mktmpdir do |root|
      Setup.stub(:settings, {}) do
        Setup.stub(:remember, nil) do
          Setup.stub(:models, [model]) do
            Setup.stub(:drafters, [mtp, none]) do
              Setup.stub(:servers, []) do
                Setup.stub(:board, {free: 15 << 30, host: 16 << 30, vision_gpu: true}) do
                  Setup.stub(:trial, trial) do
                    Setup.stub(:missing_drafts, []) do
                      Setup::Wizard.new(Setup::Screen.new(StringIO.new(answers), output), root: root).run
                    end
                  end
                end
              end
            end
          end
        end
      end
      script = File.read(File.join(root, 'run_qwen4_35b_a3b_ud_iq3_xxs.sh'))
      assert script.end_with?(%(--model "$MODEL" --context-size 262144 --draft "$DRAFT" "${cache[@]}" "$@"\n))
      assert_includes script, 'SESSIONS="${SESSIONS:-${XDG_CACHE_HOME:-$HOME/.cache}/citron/qwen4_35b_a3b_ud_iq3_xxs.sessions}"'
      assert_includes script, %([ "$SESSIONS" = off ] || cache=(--cache-file "$SESSIONS")\n)
      assert_includes script, '#   experts   all on the board'
      assert File.executable?(File.join(root, 'run_qwen4_35b_a3b_ud_iq3_xxs.sh'))
      assert File.directory?(File.join(root, 'draft'))
    end
    text = output.string
    assert_includes text, 'failed: the graphs need 13.900 GiB more device memory than the board has free'
    assert_includes text, 'None of them ran with these settings.'
    assert_includes text, '(recommended: the fastest)'
    assert_includes text, 'there is nothing to map'
    assert_equal 2, text.scan('page 4 of 6').size
  end

  # Pages one to six with the board stubbed, a 262K context and no images.
  # `rest` are the answers from page four on. Returns the output and the script.
  def wizard(candidates, trial, rest)
    answers = (['1', '2', '1'] + rest).join("\n") + "\n"
    output = StringIO.new
    script = nil
    Dir.mktmpdir do |root|
      stubs = {settings: {}, remember: nil, models: [model], drafters: candidates, servers: [],
               board: {free: 15 << 30, host: 16 << 30, vision_gpu: true}, trial: trial, missing_drafts: []}
      run = stubs.reduce(-> { Setup::Wizard.new(Setup::Screen.new(StringIO.new(answers), output), root: root).run }) do |inner, (name, value)|
        -> { Setup.stub(name, value) { inner.call } }
      end
      run.call
      script = File.read(File.join(root, 'run_qwen4_35b_a3b_ud_iq3_xxs.sh'))
    end
    [output.string, script]
  end

  # The fastest drafter is recommended and the user takes any: here a larger
  # file that was not timed, because the board is short, and is timed when
  # it is chosen. One that then fails sends the user back to the list.
  def test_page_four_recommends_the_fastest_and_lets_the_user_take_any_drafter
    Dir.mktmpdir do |dir|
      files = {'small.gguf' => 10, 'large.gguf' => 20, 'flash.gguf' => 5}.to_h { |name, size| [name, File.join(dir, name).tap { |path| File.write(path, 'x'*size) }] }
      small, large = %w[small.gguf large.gguf].map { |name| Setup::Drafter.new(:mtp, files[name], "MTP block #{name}") }
      flash = Setup::Drafter.new(:dflash2, files['flash.gguf'], 'DFlash2 flash.gguf')
      none = Setup::Drafter.new(:none, nil, 'no drafter')
      speeds = {flash => 110.0, small => 90.0, large => 85.0, none => 70.0}
      timed = []
      trial = lambda do |config, usage: nil, &block|
        timed << config.drafter
        Setup::Result.new(config.drafter, speeds.fetch(config.drafter), [['code', 99.0]], Setup::Offload.new(500, 0.6, 1.0), nil)
      end
      # Page four: the fourth line is the file that was not timed. Page five: keep the shipped map.
      text, script = wizard([flash, large, small, none], trial, ['4', '3', '', 'n'])
      assert_equal [flash, small, none, large], timed
      assert_match(/1\) DFlash2 flash.gguf +110.0 tok\/s  \(recommended: the fastest\)/, text)
      assert_match(/4\) MTP block large.gguf +not timed yet/, text)
      assert_includes script, %(DRAFT="#{files['large.gguf']}")
      assert_includes script, 'drafter   MTP block large.gguf, 85 tok/s in calibration'

      failing = lambda do |config, usage: nil, &block|
        next Setup::Result.new(config.drafter, nil, nil, nil, 'the graphs need 0.400 GiB more device memory than the board has free') if config.drafter == large
        trial.call(config)
      end
      text, script = wizard([flash, large, small, none], failing, ['4', '2', '3', '', 'n'])
      assert_includes text, 'It does not run with these settings. Choose another.'
      assert_includes script, %(DRAFT="#{files['small.gguf']}")
    end
  end

  # The new expert map may put another drafter ahead. Setup says so and asks,
  # and only someone who took the recommended drafter on page four.
  def test_page_five_asks_before_it_changes_the_drafter
    mtp = Setup::Drafter.new(:mtp, '/data/mtp.gguf', 'MTP block mtp.gguf')
    flash = Setup::Drafter.new(:dflash2, '/data/flash.gguf', 'DFlash2 flash.gguf')
    results = [Setup::Result.new(mtp, 90.0, [], nil, nil), Setup::Result.new(flash, 88.0, [], nil, nil)]
    recheck = lambda do |answer, recommended:, speed: 100.0|
      config = Setup::Config.new(model: model, context: 262_144, drafter: mtp, results: results, speed: 92.0, recommended: recommended)
      output = StringIO.new
      wizard = Setup::Wizard.new(Setup::Screen.new(StringIO.new(answer), output), root: Dir.tmpdir)
      wizard.instance_variable_set(:@config, config)
      trials = 0
      Setup.stub(:trial, ->(trial, usage: nil) { trials += 1; Setup::Result.new(trial.drafter, speed, [], nil, nil) }) { wizard.send(:recheck, '/tmp/usage.bin') }
      [config, output.string, trials]
    end
    config, text, = recheck.("2\n", recommended: true)
    assert_equal mtp, config.drafter
    assert_includes text, 'more than 5% faster than MTP block mtp.gguf with the new map'
    assert_match(/1\) DFlash2 flash.gguf +100.0 tok\/s  \(recommended now\)/, text)
    config, = recheck.("\n", recommended: true)
    assert_equal [flash, 100.0], [config.drafter, config.speed]
    config, text, = recheck.('', recommended: true, speed: 93.0)
    assert_equal mtp, config.drafter
    assert_includes text, 'MTP block mtp.gguf is still the one recommended'
    config, text, trials = recheck.('', recommended: false)
    assert_equal [mtp, '', 0], [config.drafter, text, trials]
  end

  def test_the_offload_line_of_a_server_log_is_read
    offload = Setup.offload("x\nexpert offload: 4203 experts (5.441 GiB) in system memory, 7.3% of profiled routing\n")
    assert_equal [4203, 5.441, 7.3], offload.to_a
    assert_nil Setup.offload('nothing left the board')
  end

  def test_the_coldest_experts_follow_the_order_of_expert_offload
    #        layer 0      layer 1
    counts = [5, 0, 0, 9, 1, 0, 7, 0]
    # Equal counts: the higher expert first, then the lower layer.
    assert_equal [7, 2, 1, 5], Setup.cold(counts, 4, 4)
  end

  def test_the_shipped_map_carries_a_third_of_a_blend
    blend = Setup.blend([6, 0, 2, 0], [1, 1, 0, 2])
    assert_equal [6*16+16, 16, 2*16, 32], blend
    assert_equal 2*[1, 1, 0, 2].sum*16, [6, 0, 2, 0].sum*16
    assert_equal [1, 1, 0, 2], Setup.blend([0, 0, 0, 0], [1, 1, 0, 2])
    assert_equal [6, 0, 2, 0], Setup.blend([6, 0, 2, 0], nil)
  end

  def test_a_new_map_is_judged_on_samples_it_has_not_seen
    # Two experts in one layer; the shipped map calls expert 1 cold, but
    # every sample uses it more than expert 0.
    parts = [[1, 9], [2, 8], [0, 10]]
    shipped, fresh = Setup.held_out(parts, [100, 1], 2, 1)
    assert_in_delta 27.0/30, shipped
    assert_in_delta 3.0/30, fresh
    assert_equal [nil, nil], Setup.held_out([[0, 0]], [1, 1], 2, 1)
  end

  def test_a_manual_page_loses_its_typesetting
    roff = ".\\\" comment\n.TH LS 1\n.SH NAME\nls \\- list \\fBfiles\\fR\n'\\\" t\n"
    assert_equal "LS 1\nNAME\nls - list files\n", Setup::Corpus.plain(roff)
  end

  def test_samples_come_from_the_checkout_and_from_the_users_folder
    Dir.mktmpdir do |dir|
      own = File.join(dir, 'own')
      Dir.mkdir(own)
      File.write(File.join(own, 'notes.txt'), 'The quick brown fox jumps over the lazy dog. ' * 100)
      File.binwrite(File.join(own, 'blob.bin'), "\0\1\2\3" * 1000)
      samples = Setup::Corpus.build(dir, own: own).map { |path| File.basename(path) }
      assert_includes samples, 'ruby.txt'
      assert_includes samples, 'chat.txt'
      assert_includes samples, 'own-1.txt'
      refute_includes samples, 'own-2.txt'
    end
  end

  # A GGUF file with one tensor and no data, which is all that the search
  # for tables reads. A second shard says so in split.no.
  def gguf(path, tensor, type)
    string = ->(text) { [text.bytesize].pack('Q<')+text }
    split = path.end_with?('-00002-of-00002.gguf') ? string.call('split.no')+[2,1].pack('L<S<') : ''
    File.binwrite(path, 'GGUF'+[3,1,split.empty? ? 0 : 1].pack('L<Q<Q<')+split+string.call(tensor)+[2,128,4].pack('L<Q<Q<')+[type,0].pack('L<Q<'))
  end

  # A drafter file as page four reads it: the type of its matrices and of its
  # two selector tables.
  def draft_gguf(path, weights, tables)
    string = ->(text) { [text.bytesize].pack('Q<')+text }
    tensors = {'fc.weight'=>weights, 'selector_hidden.weight'=>weights,
               'selector_predecessor.weight'=>tables, 'selector_successor.weight'=>tables}
    File.binwrite(path, 'GGUF'+[3,tensors.size,0].pack('L<Q<Q<')+
                        tensors.map { |name, type| string.call(name)+[2,128,4].pack('L<Q<Q<')+[type,0].pack('L<Q<') }.join)
  end

  def test_a_dflash2_drafter_is_bf16_or_a_supported_quantization_with_bf16_tables
    require_relative '../lib/citron/draft_graph'
    assert_equal Citron::DraftGraph::MATRIX_FORMAT.keys, Setup::DFLASH2_WEIGHTS
    assert_equal Citron::DraftGraph::SELECTOR_TABLES, Setup::DFLASH2_TABLES
    types = Citron::GGUF::TYPES
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'draft.gguf')
      Setup::DFLASH2_WEIGHTS.each do |type|
        draft_gguf(path, types.index(type), types.index('BF16'))
        assert_equal :dflash2, Setup.drafter(path)&.kind, type
      end
      # llama-quantize also quantizes the tables unless it is told to keep them.
      draft_gguf(path, types.index('Q4_K'), types.index('Q4_K'))
      assert_nil Setup.drafter(path)
      draft_gguf(path, types.index('IQ4_XS'), types.index('BF16'))
      assert_nil Setup.drafter(path)
    end
  end

  def test_a_model_may_read_its_own_table_or_a_q8_table_from_its_folder
    Dir.mktmpdir do |dir|
      first = File.join(dir, 'Model-Q4-00001-of-00002.gguf')
      gguf(first, 'token_embd.weight', 7)
      gguf(File.join(dir, 'Model-Q4-00002-of-00002.gguf'), 'per_layer_token_embd.weight', 20)
      gguf(File.join(dir, 'Model-engram-Q8_0.gguf_file'), 'per_layer_token_embd.weight', 8)
      # A copy of the same table, a smaller table of another model and a file that is no table.
      gguf(File.join(dir, 'Other-00002-of-00002.gguf'), 'per_layer_token_embd.weight', 8)
      gguf(File.join(dir, 'Small-00002-of-00002.gguf'), 'per_layer_token_embd.weight', 20)
      File.write(File.join(dir, 'Model-engram-Q8_0.gguf.done'), '')
      tables = Setup.tables_for(first)
      assert_equal %w[Model-Q4-00002-of-00002.gguf Model-engram-Q8_0.gguf_file], tables.map { |table| File.basename(table.path) }
      assert_equal [%w[IQ4_NL] + [true], %w[Q8_0] + [false]], tables.map { |table| [table.type, table.own] }
      assert_equal "the model's own", tables.first.label
      # A model without a second shard borrows a table, the Q8_0 one unless another is chosen,
      alone = File.join(dir, 'Model-IQ3-00001-of-00002.gguf')
      gguf(alone, 'token_embd.weight', 7)
      assert_equal %w[Model-engram-Q8_0.gguf_file Model-Q4-00002-of-00002.gguf], Setup.tables_for(alone).map { |table| File.basename(table.path) }
      # also when the folder holds the table at other precisions. A type that cannot hold it is left out.
      gguf(File.join(dir, 'Model-engram-BF16.gguf_file'), 'per_layer_token_embd.weight', 30)
      gguf(File.join(dir, 'Model-engram-Q5_1.gguf_file'), 'per_layer_token_embd.weight', 7)
      gguf(File.join(dir, 'Model-engram-Q6_K.gguf_file'), 'per_layer_token_embd.weight', 14)
      assert_equal %w[Q8_0 BF16 Q5_1 IQ4_NL], Setup.tables_for(alone).map(&:type)
      assert_equal %w[IQ4_NL Q8_0 BF16 Q5_1], Setup.tables_for(first).map(&:type)
      # and for llama.cpp a neighbour's second shard: the file that is not numbered as one will not do.
      assert_equal 'Model-Q4-00002-of-00002.gguf', File.basename(Setup.shard_for(alone))
      assert_equal 'Model-Q4-00002-of-00002.gguf', File.basename(Setup.shard_for(first))
    end
  end

  def test_page_one_asks_which_table_when_there_is_a_choice
    own = model
    engram = Setup::Table.new(path: '/data/models/Qwen4-35B-A3B-engram-Q8_0.gguf_file', type: 'Q8_0', bytes: 20 << 30, own: false)
    own.tables << engram
    output = StringIO.new
    remembered = {}
    linked = []
    Dir.mktmpdir do |root|
      Setup.stub(:settings, {}) do
        Setup.stub(:remember, ->(values) { remembered.merge!(values) }) do
          Setup.stub(:models, [own]) do
            Setup.stub(:link, ->(model) { linked << [model.table, model.linked?] }) do
              wizard = Setup::Wizard.new(Setup::Screen.new(StringIO.new("1\n2\n"), output), root: root)
              assert_equal :next, wizard.send(:model)
            end
          end
        end
      end
    end
    assert_includes output.string, 'Which n-gram table should it read?'
    assert_match(/1\) the model's own +IQ4_NL +10\.0 GiB/, output.string)
    assert_match(/2\) Qwen4-35B-A3B-engram-Q8_0\.gguf_file +Q8_0 +20\.0 GiB/, output.string)
    assert_equal [[engram.path, false]], linked
    assert_equal engram.path, remembered['table']
    # The model keeps its second shard, so nothing is linked, and the script
    # and the trials tell Citron which table to read.
    script = Setup.script(Setup::Config.new(model: own, context: 131_072, drafter: Setup::Drafter.new(:none, nil, 'no drafter')))
    assert_includes script, 'TABLE="/data/models/Qwen4-35B-A3B-engram-Q8_0.gguf_file"'
    assert_includes script, 'export CITRON_TABLE="${CITRON_TABLE:-$TABLE}"'
    assert_includes script, 'for file in "$MODEL" "$TABLE"; do'
    refute_includes script, 'ln -sfn'
    assert script.end_with?(%(--model "$MODEL" --context-size 131072 "${cache[@]}" "$@"\n))
    assert_equal({'CITRON_TABLE' => engram.path}, own.environment)
  end

  def test_a_model_without_a_second_shard_borrows_one_and_may_read_another_table
    borrowed = model(own_table: false)
    assert borrowed.linked?
    assert_equal({}, borrowed.environment)
    borrowed.table = '/data/models/Qwen4-35B-A3B-engram-Q8_0.gguf_file'
    script = Setup.script(Setup::Config.new(model: borrowed, context: 131_072, drafter: Setup::Drafter.new(:none, nil, 'no drafter')))
    assert_includes script, 'SHARD="/data/models/Other-00002-of-00002.gguf"'
    assert_includes script, 'ln -sfn "$SHARD" "models/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf"'
    assert_includes script, 'export CITRON_TABLE="${CITRON_TABLE:-$TABLE}"'
    assert_includes script, 'for file in "$MODEL" "$SHARD" "$TABLE"; do'
  end

  def test_a_borrowed_table_is_linked_and_checked_by_the_script
    config = Setup::Config.new(model: model(own_table: false), context: 262_144, vision: :gpu, projector: '/data/mmproj-F16.gguf',
                               drafter: Setup::Drafter.new(:mtp, File.join(Setup::ROOT, 'exp/mtp.gguf'), 'MTP block mtp.gguf'),
                               usage: File.join(Setup::ROOT, 'models/Qwen4-35B-A3B-UD-IQ3_XXS.expert-usage.bin'),
                               offload: Setup::Offload.new(4203, 5.441, 7.3), speed: 131.4)
    script = Setup.script(config, date: '2026-12-13')
    assert_includes script, 'SHARD="/data/models/Other-00002-of-00002.gguf"'
    assert_includes script, 'ln -sfn "$SHARD" "models/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf"'
    assert_includes script, 'for file in "$MODEL" "$SHARD" "$DRAFT" "$MMPROJ"; do'
    refute_includes script, 'CITRON_TABLE'
    assert_includes script, '[ -f "$USAGE" ] && export CITRON_EXPERT_USAGE="${CITRON_EXPERT_USAGE:-$USAGE}"'
    assert_includes script, '#   experts   4,203 of 10,240 (5.441 GiB) in system memory'
    assert script.end_with?(%(exec bin/citron --listen "${LISTEN:-0.0.0.0:9931}" --model "models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf" ) +
                            %(--context-size 262144 --draft "$DRAFT" --mmproj "$MMPROJ" --mmproj-gpu "${cache[@]}" "$@"\n))
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'run.sh')
      File.write(path, script)
      assert system('bash', '-n', path)
    end
  end

  # The encoder can run on the GPU from system memory, which the script
  # and the measuring server both ask for.
  def test_an_encoder_in_system_memory_is_named_in_the_command
    own = model
    config = Setup::Config.new(model: own, context: 131_072, vision: :gpu_system, projector: '/data/mmproj-F16.gguf',
                               drafter: Setup::Drafter.new(:mtp, own.launch, 'MTP block built into the model'))
    script = Setup.script(config, date: '2026-12-15')
    assert_includes script, '#   images    encoded on the GPU from system memory with mmproj-F16.gguf'
    assert_includes script, '--mmproj "$MMPROJ" --mmproj-gpu=system "${cache[@]}" "$@"'
    assert_equal ['--mmproj', '/data/mmproj-F16.gguf', '--mmproj-gpu=system'], Setup.command(config, '127.0.0.1:1').last(3)
    config.vision = :cpu
    refute_includes Setup.script(config, date: '2026-12-15'), '--mmproj-gpu'
    assert_includes Setup.script(config, date: '2026-12-15'), '#   images    encoded on the CPU with mmproj-F16.gguf'
  end

  def test_a_model_with_its_own_table_and_block_needs_no_links
    own = model
    config = Setup::Config.new(model: own, context: 131_072, drafter: Setup::Drafter.new(:mtp, own.launch, 'MTP block built into the model'))
    script = Setup.script(config, date: '2026-12-13')
    refute_includes script, 'ln -sfn'
    refute_includes script, 'DRAFT='
    refute_includes script, 'CITRON_EXPERT_USAGE'
    assert script.end_with?(%(--model "$MODEL" --context-size 131072 --draft "$MODEL" "${cache[@]}" "$@"\n))
    plain = Setup.script(Setup::Config.new(model: own, context: 131_072, drafter: Setup::Drafter.new(:none, nil, 'no drafter')))
    assert plain.end_with?(%(--model "$MODEL" --context-size 131072 "${cache[@]}" "$@"\n))
  end

  def test_the_command_for_a_trial_matches_the_choices
    config = Setup::Config.new(model: model, context: 409_600, vision: :cpu, projector: '/data/mmproj-F16.gguf',
                               drafter: Setup::Drafter.new(:dflash2, '/data/draft.gguf', 'DFlash2'))
    assert_equal ['--listen', '127.0.0.1:1', '--model', model.path, '--context-size', '409600', '--draft', '/data/draft.gguf',
                  '--mmproj', '/data/mmproj-F16.gguf'], Setup.command(config, '127.0.0.1:1').drop(2)
  end

  def test_larger_files_of_one_drafter_wait_for_a_board_with_memory_to_spare
    Dir.mktmpdir do |dir|
      files = {'small.gguf' => 10, 'large.gguf' => 20, 'flash.gguf' => 5}.to_h { |name, size| [name, File.join(dir, name).tap { |path| File.write(path, 'x'*size) }] }
      mtp = %w[large.gguf small.gguf].map { |name| Setup::Drafter.new(:mtp, files[name], name) }
      flash = Setup::Drafter.new(:dflash2, files['flash.gguf'], 'flash')
      none = Setup::Drafter.new(:none, nil, 'no drafter')
      first, larger = Setup.shortlist([flash, *mtp, none])
      assert_equal [flash, mtp[1], none], first
      assert_equal [mtp[0]], larger
    end
  end

  # A server on a local port: /start redirects to /file, which honours a
  # Range header. Yields the base URL and the request heads it received.
  def serving(body)
    server = TCPServer.new('127.0.0.1', 0)
    heads = []
    thread = Thread.new do
      loop do
        client = server.accept
        head = +''
        head << client.readpartial(4096) until head.include?("\r\n\r\n")
        heads << head
        if head.start_with?('GET /start ')
          client.write("HTTP/1.1 302 Found\r\nLocation: /file\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        elsif head.start_with?('GET /file ')
          first = head[/^Range: bytes=(\d+)-/i, 1]
          part = first ? body.byteslice(first.to_i..) : body
          status = first ? "206 Partial Content\r\nContent-Range: bytes #{first}-#{body.bytesize-1}/#{body.bytesize}" : '200 OK'
          client.write("HTTP/1.1 #{status}\r\nContent-Length: #{part.bytesize}\r\nConnection: close\r\n\r\n")
          client.write(part)
        else
          client.write("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        end
        client.close
      end
    rescue IOError, SystemCallError
      nil
    end
    yield "http://127.0.0.1:#{server.addr[1]}", heads
  ensure
    server&.close
    thread&.join(2)
  end

  def test_a_download_follows_a_redirection_and_continues_a_partial_file
    body = Random.new(7).bytes(300_000)
    sha256 = Digest::SHA256.hexdigest(body)
    Dir.mktmpdir do |dir|
      serving(body) do |base, heads|
        whole, seen = File.join(dir, 'whole.gguf'), []
        Setup.fetch("#{base}/start", whole, bytes: body.bytesize, sha256: sha256) { |have| seen << have }
        assert_equal body, File.binread(whole)
        assert_equal body.bytesize, seen.last
        refute File.exist?("#{whole}.part")
        refute_match(/^Range:/i, heads.last)

        resumed = File.join(dir, 'resumed.gguf')
        File.binwrite("#{resumed}.part", body.byteslice(0, 100_000))
        Setup.fetch("#{base}/start", resumed, bytes: body.bytesize, sha256: sha256)
        assert_equal body, File.binread(resumed)
        assert_match(/^Range: bytes=100000-/i, heads.last)
      end
    end
  end

  def test_a_download_that_does_not_match_its_checksum_or_is_refused_leaves_no_file
    body = 'x'*5000
    Dir.mktmpdir do |dir|
      serving(body) do |base, _|
        path = File.join(dir, 'bad.gguf')
        error = assert_raises(Setup::Failure) { Setup.fetch("#{base}/file", path, bytes: body.bytesize, sha256: '0'*64) }
        assert_match(/checksum/, error.message)
        refute File.exist?(path)
        refute File.exist?("#{path}.part")
        error = assert_raises(Setup::Failure) { Setup.fetch("#{base}/nothing", path, bytes: body.bytesize, sha256: '0'*64) }
        assert_match(/404/, error.message)
        refute File.exist?(path)
      end
    end
  end

  def test_page_four_fetches_what_draft_lacks_and_goes_on_without_a_file_that_fails
    fetched = []
    fetch = lambda do |url, path, bytes:, sha256:, &progress|
      fetched << url
      raise Setup::Failure, 'the server answered 503 Service Unavailable' if url.end_with?('Q8_0.gguf') && url.include?('mtp-')
      progress&.call(bytes)
      File.write(path, 'x')
    end
    output = StringIO.new
    Dir.mktmpdir do |root|
      dir = File.join(root, 'draft')
      FileUtils.mkdir_p(dir)
      name, bytes, = Setup::DRAFTS.first
      File.open(File.join(dir, name), 'wb') { |file| file.truncate(bytes) }      # already there, as a sparse file
      Setup.stub(:settings, {}) do
        Setup.stub(:fetch, fetch) do
          Setup::Wizard.new(Setup::Screen.new(StringIO.new, output), root: root).send(:download, dir)
        end
      end
      assert_equal Setup::DRAFTS[1..].map { |file, _, _| "#{Setup::DRAFT_REPO}/resolve/main/#{file}" }, fetched
      assert File.exist?(File.join(dir, Setup::DRAFTS[1][0]))
    end
    text = output.string
    assert_includes text, 'Downloading 4 drafter files (3.5 GiB) into draft/'
    assert_match(/Qwen4-35B-A3B-DFlash2-Q4_K_M\.gguf +0\.4 GiB +done/, text)
    assert_match(/Qwen4-35B-A3B-DFlash2-Q8_0\.gguf +0\.5 GiB +done/, text)
    assert_match(/mtp-Qwen4-35B-A3B-Q8_0\.gguf +1\.9 GiB +not downloaded: the server answered 503/, text)
    assert_match(/Qwen4-35B-A3B-DFlash2-BF16\.gguf +0\.7 GiB +done/, text)
    assert_equal 5, Setup::DRAFTS.size
    Setup::DRAFTS.each { |_, _, sha256| assert_match(/\A\h{64}\z/, sha256) }
  end

  def test_a_drafter_that_is_in_two_folders_is_timed_once_from_the_first
    Dir.mktmpdir do |root|
      dirs = %w[draft exp].map { |name| File.join(root, name).tap { |dir| FileUtils.mkdir_p(dir) } }
      dirs.each { |dir| File.write(File.join(dir, 'mtp.gguf'), 'same') }
      File.write(File.join(dirs[1], 'other.gguf'), 'different')
      Setup.stub(:drafter, ->(path) { Setup::Drafter.new(:mtp, path, File.basename(path)) }) do
        found = Setup.drafters(model, dirs)
        assert_equal [File.realpath(File.join(dirs[0], 'mtp.gguf')), File.realpath(File.join(dirs[1], 'other.gguf')), nil], found.map(&:path)
      end
    end
  end

  def test_a_trial_never_changes_what_makes_the_server_load_the_model_again
    bodies = [Setup::WARMUP, *Setup::PROMPTS.map(&:last)]
    bodies.each { |body| assert_empty body.keys & %i[temperature top_k presence_penalty repetition_penalty reasoning_effort] }
    assert_equal Setup::EVERYDAY.map(&:last), Setup::EVERYDAY.map(&:last).sort_by { |think| think ? 1 : 0 }
  end

  def test_the_screen_takes_defaults_numbers_and_back
    output = StringIO.new
    screen = Setup::Screen.new(StringIO.new("\n9\nx\n2\nb\nmaybe\ny\n"), output)
    assert_equal 0, screen.choose('Pick', %w[a b])
    assert_equal 1, screen.choose('Pick', %w[a b])
    assert_equal :back, screen.choose('Pick', %w[a b], back: true)
    assert_equal true, screen.confirm('Sure?', false)
    assert_includes output.string, 'Enter a number from 1 to 2.'
    assert_raises(Setup::Quit) { screen.ask('More') }
    assert_raises(Setup::Quit) { Setup::Screen.new(StringIO.new("q\n"), StringIO.new).choose('Pick', %w[a b]) }
  end
end
