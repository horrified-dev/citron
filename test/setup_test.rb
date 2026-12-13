require 'minitest/autorun'
require 'stringio'
require 'tmpdir'
require_relative '../lib/citron/setup'

class SetupTest < Minitest::Test
  Setup = Citron::Setup

  def model(own_table: true, dir: '/data/models')
    Setup::Model.new(path: "#{dir}/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", name: 'Qwen4-35B-A3B-UD-IQ3_XXS', bytes: 16 << 30,
                     context: 1_048_576, table: "#{dir}/#{own_table ? 'Qwen4-35B-A3B-UD-IQ3_XXS' : 'Other'}-00002-of-00002.gguf",
                     own_table: own_table, mtp: true, layers: 40, experts: 256)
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
                    Setup::Wizard.new(Setup::Screen.new(StringIO.new(answers), output), root: root).run
                  end
                end
              end
            end
          end
        end
      end
      script = File.read(File.join(root, 'run_qwen4_35b_a3b_ud_iq3_xxs.sh'))
      assert script.end_with?(%(--model "$MODEL" --context-size 262144 --draft "$DRAFT" "$@"\n))
      assert_includes script, '#   experts   all on the board'
      assert File.executable?(File.join(root, 'run_qwen4_35b_a3b_ud_iq3_xxs.sh'))
    end
    text = output.string
    assert_includes text, 'failed: the graphs need 13.900 GiB more device memory than the board has free'
    assert_includes text, 'None of them ran with these settings.'
    assert_includes text, '(fastest)'
    assert_includes text, 'there is nothing to map'
    assert_equal 2, text.scan('page 4 of 6').size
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

  def test_a_borrowed_table_is_linked_and_checked_by_the_script
    config = Setup::Config.new(model: model(own_table: false), context: 262_144, vision: :gpu, projector: '/data/mmproj-F16.gguf',
                               drafter: Setup::Drafter.new(:mtp, File.join(Setup::ROOT, 'exp/mtp.gguf'), 'MTP block mtp.gguf'),
                               usage: File.join(Setup::ROOT, 'models/Qwen4-35B-A3B-UD-IQ3_XXS.expert-usage.bin'),
                               offload: Setup::Offload.new(4203, 5.441, 7.3), speed: 131.4)
    script = Setup.script(config, date: '2026-12-13')
    assert_includes script, 'TABLE="/data/models/Other-00002-of-00002.gguf"'
    assert_includes script, 'ln -sfn "$TABLE" "models/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf"'
    assert_includes script, 'for file in "$MODEL" "$TABLE" "$DRAFT" "$MMPROJ"; do'
    assert_includes script, '[ -f "$USAGE" ] && export CITRON_EXPERT_USAGE="${CITRON_EXPERT_USAGE:-$USAGE}"'
    assert_includes script, '#   experts   4,203 of 10,240 (5.441 GiB) in system memory'
    assert script.end_with?(%(exec bin/citron --listen "${LISTEN:-0.0.0.0:9931}" --model "models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf" ) +
                            %(--context-size 262144 --draft "$DRAFT" --mmproj "$MMPROJ" --mmproj-gpu "$@"\n))
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'run.sh')
      File.write(path, script)
      assert system('bash', '-n', path)
    end
  end

  def test_a_model_with_its_own_table_and_block_needs_no_links
    own = model
    config = Setup::Config.new(model: own, context: 131_072, drafter: Setup::Drafter.new(:mtp, own.launch, 'MTP block built into the model'))
    script = Setup.script(config, date: '2026-12-13')
    refute_includes script, 'ln -sfn'
    refute_includes script, 'DRAFT='
    refute_includes script, 'CITRON_EXPERT_USAGE'
    assert script.end_with?(%(--model "$MODEL" --context-size 131072 --draft "$MODEL" "$@"\n))
    plain = Setup.script(Setup::Config.new(model: own, context: 131_072, drafter: Setup::Drafter.new(:none, nil, 'no drafter')))
    assert plain.end_with?(%(--model "$MODEL" --context-size 131072 "$@"\n))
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
