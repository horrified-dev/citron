require 'digest'
require 'fileutils'
require 'json'
require 'net/http'
require 'open3'
require 'rbconfig'
require 'socket'
require 'tmpdir'
require 'zlib'
require_relative 'gguf'
require_relative 'expert_offload'

module Citron
  # The six pages behind setup.sh. They lead from a model file to a run
  # script: model, context size, images, drafter calibration, expert map,
  # and the script itself. Pages four and five start Citron on the board.
  module Setup
    ROOT = File.expand_path('../..', __dir__)
    SETTINGS = File.join(ROOT, '.citron-setup.json')
    FIRST = /-00001-of-00002\.gguf\z/
    SECOND = '-00002-of-00002.gguf'
    PAGES = 6
    CONTEXTS = {131_072 => '131K', 262_144 => '262K', 409_600 => '400K', 524_288 => '512K',
                786_432 => '768K', 1_048_576 => '1M'}.freeze
    # Ten attention layers each keep 1,088 bytes of keys and values and 64
    # bytes of pooled index keys per token.
    CONTEXT_BYTES = 11_520
    LISTEN = '0.0.0.0:9931'
    # Tokens read for the expert map, at about 80 a second.
    MAP_TOKENS = 8_000
    # Ready-made drafter files for Qwen4-35B-A3B, which page four keeps in
    # draft/: the model's current MTP block in two sizes and the DFlash2
    # drafter in three, as [name, bytes, SHA-256]. They are fetched in this
    # order, the smallest file of each kind first.
    DRAFT_REPO = 'https://huggingface.co/pinkpink96/Qwen4-35B-A3B-MTP-DFlash2-GGUF'
    DRAFTS = [
      ['mtp-Qwen4-35B-A3B-Q4_K.gguf', 1_207_308_032, '10363923316e9f9735a982f4c586e6c81d069c8e5cd94b484a1915a4e1e4cc4b'],
      ['Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf', 423_874_784, 'd850d5d12bc7a1db240d1c40b49f2fae74bd10ac081eed5018fba4361c9457c9'],
      ['Qwen4-35B-A3B-DFlash2-Q8_0.gguf', 550_808_832, '7edcdaf1c20aa629e2638fbde50310db5f560aa3dabb863cddf47e7bd185ef18'],
      ['mtp-Qwen4-35B-A3B-Q8_0.gguf', 2_005_577_472, '0a1ed0007c21dcf67b75857e9c8564ff138236ce5b5e4460706c4350cf1e7422'],
      ['Qwen4-35B-A3B-DFlash2-BF16.gguf', 801_485_024, 'd38c04aaa77226f653678aa95dcfab5bd29aa440ebde0b72cd590881c5c9b912']
    ].freeze
    # The DFlash2 files that Citron reads, as DraftGraph checks them (this
    # file stays clear of the GPU library): the type of the matrices, and the
    # two selector tables, which must be BF16.
    DFLASH2_WEIGHTS = %w[BF16 Q8_0 Q4_K Q5_K Q6_K].freeze
    DFLASH2_TABLES = %w[selector_predecessor.weight selector_successor.weight].freeze
    # The precisions of the n-gram table that a model may borrow, the usual
    # one first. Its rows are 128 values wide, so the K quantizations, whose
    # blocks hold 256, cannot store it.
    TABLE_TYPES = %w[Q8_0 BF16 Q5_1 IQ4_NL].freeze
    # What a download may raise when the network or the server fails.
    NETWORK = [SocketError, SystemCallError, IOError, Timeout::Error, OpenSSL::SSL::SSLError, Net::ProtocolError].freeze

    Failure = Class.new(StandardError)
    Quit = Class.new(StandardError)

    # An n-gram table that a model can read: its own second shard, or a Q8_0
    # table from the same folder.
    Table = Struct.new(:path, :type, :bytes, :own, keyword_init: true) do
      def label = own ? "the model's own" : File.basename(path).sub(/#{Regexp.escape(SECOND)}\z/, ' (second shard)')
    end

    # `table` is the n-gram table that Citron reads and `shard` the second
    # shard that llama.cpp, which reads the vocabulary, insists on finding
    # beside the model under the model's name. A model that has none
    # borrows a neighbour's and is reached through links.
    Model = Struct.new(:path, :name, :bytes, :context, :table, :shard, :tables, :mtp, :layers, :experts, keyword_init: true) do
      def link = File.join(ROOT, 'models', "#{name}-00001-of-00002.gguf")
      def linked? = shard != path.sub(FIRST, SECOND)
      def launch = linked? ? link : path
      # Whether Citron is told where the table is (CITRON_TABLE).
      def separate_table? = table != shard
      def environment = separate_table? ? {'CITRON_TABLE' => table} : {}
    end
    Drafter = Struct.new(:kind, :path, :label)
    Offload = Struct.new(:experts, :gib, :share)
    Result = Struct.new(:drafter, :speed, :runs, :offload, :error)
    # `recommended` is whether the drafter is the one that calibration put first.
    Config = Struct.new(:model, :context, :vision, :projector, :drafter, :usage, :results, :offload, :speed, :recommended, keyword_init: true)
    # Where each choice encodes images, and what the two on the GPU add to the command.
    ENCODER = {cpu: 'on the CPU', gpu: 'on the GPU', gpu_system: 'on the GPU from system memory'}.freeze
    GPU_ENCODER = {gpu: '--mmproj-gpu', gpu_system: '--mmproj-gpu=system'}.freeze

    # Every request of a trial leaves the sampling settings alone, as an
    # ordinary client does: the model thinks, then answers. Servers before
    # the output stage took its settings from each request also loaded the
    # model again when one changed, which took longer than the timing itself.
    WARMUP = {messages: [{role: 'user', content: 'Say hi.'}], max_tokens: 8}.freeze
    # One pass takes about ten seconds: code, an explanation and plain chat,
    # because the drafters differ most between those.
    PROMPTS = [
      ['code', 'Write a Python function that merges overlapping intervals in a list of (start, end) tuples, with a docstring and three usage examples.'],
      ['explain', 'A service times out now and then under load. Explain how to tell a slow database query from thread pool exhaustion, and what to change in each case.'],
      ['chat', 'Give me a relaxed three-day plan for a first visit to Lisbon, with one sentence on why each stop is worth it.']
    ].map { |name, request| [name, {messages: [{role: 'user', content: request}], max_tokens: 256}.freeze] }.freeze

    # Everyday requests whose answers join the samples for the expert map:
    # the model's own words on ordinary subjects, first six answers without
    # thinking and then four with it (one load of the model for each kind).
    # None resembles a calibration request, so that timing those again
    # afterwards is a fair check of the map.
    EVERYDAY = [
      ['Write a short, friendly email to a landlord asking when the broken heating will be fixed.', false],
      ['Explain how vaccines train the immune system, for a curious twelve-year-old.', false],
      ['Suggest a week of simple dinners for two people, with a shopping list.', false],
      ['Write the opening of a short story about a lighthouse keeper who finds a message in a bottle.', false],
      ['Summarize the plot of Romeo and Juliet in five sentences.', false],
      ['How do I get red wine out of a carpet?', false],
      ['What were the main causes of the First World War? Keep it to a few paragraphs.', true],
      ['Compare renting a home with buying one, and list the main trade-offs.', true],
      ['I feel stuck in my job. Which questions should I ask myself before I decide to quit?', true],
      ['Explain compound interest with a worked example.', true]
    ].freeze

    module_function

    def commas(number) = number.to_s.reverse.scan(/\d{1,3}/).join(',').reverse

    def gib(bytes) = format('%.1f GiB', bytes.fdiv(1 << 30))

    def script_name(name) = "run_#{name.downcase.gsub(/[^a-z0-9]+/, '_').gsub(/\A_+|_+\z/, '')}.sh"

    def settings
      JSON.parse(File.read(SETTINGS))
    rescue SystemCallError, JSON::ParserError
      {}
    end

    def remember(values)
      File.write(SETTINGS, JSON.pretty_generate(settings.merge(values)) + "\n")
    rescue SystemCallError
      nil
    end

    # Where model files may be: models/, the folders its links point into,
    # CITRON_MODELS, and the folders used before.
    def model_dirs(extra = [])
      local = File.join(ROOT, 'models')
      linked = Dir.glob(File.join(local, '*.gguf')).filter_map do |file|
        File.dirname(File.realpath(file)) if File.symlink?(file) && File.exist?(file)
      end
      dirs = [local] + linked + ENV.fetch('CITRON_MODELS', '').split(':') + extra
      dirs.map { |dir| File.expand_path(dir) }.uniq.select { |dir| File.directory?(dir) }
    end

    def models(dirs)
      paths = dirs.flat_map { |dir| Dir.glob(File.join(dir, '*-00001-of-00002.gguf')).sort }
      paths.select { |path| File.exist?(path) }.map { |path| File.realpath(path) }.uniq.filter_map { |path| model(path) }
    end

    def model(path)
      gguf = GGUF.new(path)
      meta = gguf.metadata
      return unless meta['general.architecture'] == 'qwen4exp' && path.match?(FIRST)
      blocks, extra = meta.fetch('qwen4exp.block_count'), meta.fetch('qwen4exp.nextn_predict_layers')
      tables = tables_for(path)
      Model.new(path: path, name: File.basename(path).sub(FIRST, ''), bytes: File.size(path),
                context: meta.fetch('qwen4exp.context_length'), table: tables.first&.path, shard: shard_for(path), tables: tables,
                mtp: extra == 1 && gguf.tensors.key?("blk.#{blocks-1}.nextn.eh_proj.weight"),
                layers: blocks-extra, experts: meta.fetch('qwen4exp.expert_count'))
    rescue StandardError
      nil
    end

    # A model's second shard, or the first one in its folder: llama.cpp
    # accepts any that is numbered as a second shard.
    def shard_for(path)
      own = path.sub(FIRST, SECOND)
      return own if File.file?(own)
      Dir.glob(File.join(File.dirname(path), "*#{SECOND}")).sort.find do |file|
        shard = GGUF.new(file)
        shard.metadata['split.no'] == 1 && shard.tensors.key?('per_layer_token_embd.weight')
      rescue StandardError
        false
      end
    end

    # The second shard holds the n-gram table, and comes first. Every
    # quantization of the model can read the table at another precision too,
    # so a model without a second shard borrows one, and any model may use
    # another: a file of its own with "engram" in its name, or the second
    # shard of a neighbour. Copies of one table are listed once, and the
    # Q8_0 table, the usual one to share, before the others.
    def tables_for(path)
      own = path.sub(FIRST, SECOND)
      dir = File.dirname(path)
      files = [own] + Dir.glob(File.join(dir, '*engram*')).sort + Dir.glob(File.join(dir, "*#{SECOND}")).sort
      shapes = {}
      tables = files.uniq.select { |file| File.file?(file) }.filter_map do |file|
        tensor = GGUF.new(file).tensors['per_layer_token_embd.weight']
        next unless tensor && (file == own || TABLE_TYPES.include?(tensor.type))
        shapes[file] = [tensor.type, tensor.dims]
        Table.new(path: file, type: tensor.type, bytes: File.size(file), own: file == own)
      rescue StandardError
        nil
      end.uniq { |table| shapes[table.path] }
      tables.sort_by.with_index { |table, at| [table.own ? 0 : 1, TABLE_TYPES.index(table.type) || TABLE_TYPES.size, at] }
    end

    def link(model)
      return unless model.linked?
      FileUtils.mkdir_p(File.dirname(model.link))
      [[model.path, model.link], [model.shard, model.link.sub(FIRST, SECOND)]].each do |source, target|
        next if File.exist?(target) && File.realpath(target) == File.realpath(source)
        File.unlink(target) if File.symlink?(target)
        raise Failure, "#{target} is in the way" if File.exist?(target)
        File.symlink(source, target)
      end
    end

    # Projector files in the folders, and those that run scripts here name.
    def projectors(dirs, remembered = nil)
      found = dirs.flat_map { |dir| Dir.glob(File.join(dir, 'mmproj*.gguf')).sort }
      Dir.glob(File.join(ROOT, 'run*.sh')).sort.each do |script|
        found += File.read(script).scan(%r{(?:\$HOME|~)?[\w./][\w./-]*mmproj[\w.-]*\.gguf}).map { |path| File.expand_path(path.sub(/\A(\$HOME|~)/, Dir.home), ROOT) }
      rescue SystemCallError
        nil
      end
      found.unshift(remembered) if remembered && File.file?(remembered)
      rank = ->(path) { %w[-F16 -BF16].index { |tag| File.basename(path).include?(tag) } || 2 }
      found.select { |path| File.file?(path) }.map { |path| File.realpath(path) }.uniq.sort_by.with_index { |path, i| [rank.(path), i] }
    end

    # The drafter files that a folder lacks, or holds only in part.
    def missing_drafts(dir)
      DRAFTS.reject { |name, bytes, _| File.size?(File.join(dir, name)) == bytes }
    end

    # Download url to path and check its size and SHA-256. An unfinished
    # download stays beside it as .part, and the next call continues it.
    # Yields the bytes on disk as they grow.
    def fetch(url, path, bytes:, sha256:)
      part = "#{path}.part"
      File.delete(part) if File.size?(part).to_i > bytes
      uri = URI(url)
      redirects = failures = 0
      until File.size?(part) == bytes
        begin
          answer = Net::HTTP.start(uri.host, uri.port, use_ssl: uri.scheme == 'https', open_timeout: 20, read_timeout: 60) do |http|
            have = File.size?(part).to_i
            request = Net::HTTP::Get.new(uri, 'User-Agent' => 'citron-setup')
            request['Range'] = "bytes=#{have}-" if have.positive?
            http.request(request) do |response|
              next unless response.is_a?(Net::HTTPSuccess)
              have = 0 unless response.is_a?(Net::HTTPPartialContent)
              File.open(part, have.zero? ? 'wb' : 'ab') do |file|
                response.read_body do |chunk|
                  file.write(chunk)
                  yield have += chunk.bytesize if block_given?
                end
              end
            end
          end
        rescue *NETWORK => e
          raise Failure, e.message if (failures += 1) > 3
          sleep failures
          next
        end
        case answer
        when Net::HTTPRedirection
          raise Failure, 'too many redirections' if (redirects += 1) > 5
          uri = URI.join(uri, answer['location'])
        when Net::HTTPSuccess then break
        else raise Failure, "the server answered #{answer.code} #{answer.message}"
        end
      end
      unless File.size?(part) == bytes && Digest::SHA256.file(part).hexdigest == sha256
        File.delete(part) if File.exist?(part)
        raise Failure, 'what arrived does not match the size and checksum of the file'
      end
      File.rename(part, path)
    end

    # The drafters to time: every usable drafter file in the folders, the
    # model's own MTP block when no newer export of it is there, and none.
    # A file that is in two folders counts once, from the earlier folder.
    def drafters(model, dirs)
      files = dirs.flat_map { |dir| Dir.glob(File.join(dir, '*.gguf')).sort }.select { |file| File.file?(file) }
      files = files.map { |file| File.realpath(file) }.uniq.uniq { |file| [File.basename(file), File.size(file)] }
      found = files.filter_map { |file| drafter(file) }
      found << Drafter.new(:mtp, model.launch, 'MTP block built into the model') if model.mtp && found.none? { |d| d.kind == :mtp }
      found + [Drafter.new(:none, nil, 'no drafter')]
    end

    # Of several files of one kind of drafter, the smallest is timed first.
    # The larger ones cost more board memory, so they are worth timing only
    # on a board that has memory to spare: [first, larger].
    def shortlist(candidates)
      smallest = candidates.select(&:path).group_by(&:kind).transform_values { |list| list.min_by { |d| File.size?(d.path) || 0 } }
      candidates.partition { |drafter| drafter.path.nil? || smallest[drafter.kind] == drafter }
    end

    def drafter(path)
      base = File.basename(path)
      return if base.match?(/-\d{5}-of-\d{5}\.gguf\z/) || base.start_with?('mmproj') || File.size(path) > 8 << 30
      gguf = GGUF.new(path)
      names = gguf.tensors.keys
      if gguf.metadata['general.architecture'] == 'qwen4exp'
        block = names.any? { |name| name.end_with?('nextn.eh_proj.weight') } && names.none? { |name| name.start_with?('blk.0.') }
        Drafter.new(:mtp, path, "MTP block #{base}") if block
      elsif DFLASH2_WEIGHTS.include?(gguf.tensors['fc.weight']&.type) && gguf.tensors.key?('selector_hidden.weight') &&
            DFLASH2_TABLES.all? { |name| gguf.tensors[name]&.type == 'BF16' }
        Drafter.new(:dflash2, path, "DFlash2 #{base}")
      end
    rescue StandardError
      nil
    end

    # Free board and system memory for Citron, and whether the image encoder
    # can run on a GPU. A child asks, so that this process stays off the board.
    def board
      code = 'require "citron"; local, host, = Citron::Compute.device_memory(nil); puts [local, host, Citron::VisionNative.gpu?].join(" ")'
      out, err, status = Open3.capture3(RbConfig.ruby, '-I', File.join(ROOT, 'lib'), '-e', code, chdir: ROOT)
      raise Failure, reason(err) unless status.success?
      local, host, gpu = out.split.last(3)
      {free: Integer(local), host: Integer(host), vision_gpu: gpu == 'true'}
    end

    # The board's memory in bytes, where the driver reports it.
    def board_total
      Dir.glob('/sys/class/drm/card*/device/mem_info_vram_total').filter_map { |file| File.read(file).to_i rescue nil }.max
    end

    # Citron servers that hold the board: [pid, address].
    def servers
      Dir.glob('/proc/[0-9]*/cmdline').filter_map do |file|
        args = File.binread(file).split("\0")
        index = args.index('--listen')
        next unless index && args.any? { |arg| arg.end_with?('bin/citron') }
        pid = file[/\d+/].to_i
        [pid, args[index+1].to_s.start_with?('-') ? '127.0.0.1:8080' : args[index+1].to_s] unless pid == Process.pid
      rescue SystemCallError
        nil
      end
    end

    def stop(pid)
      Process.kill('TERM', pid)
      200.times do
        return true unless File.exist?("/proc/#{pid}")
        sleep 0.1
      end
      false
    rescue Errno::ESRCH
      true
    rescue Errno::EPERM
      false
    end

    NOISE = /\A(WARNING: radv|ggml_vulkan|llama_|print_info|load:|init_tokenizer|Citron chat UI|\s*from |\s*\z)/

    # The message of the last error that a log shows as raised.
    def raised(log)
      log.lines(chomp: true).reverse.filter_map { |line| line[/:\d+:in .+?: (.+) \([\w:]+\)\z/, 1] }.first&.strip
    end

    # What a log gives as the cause of a failure.
    def reason(log)
      raised(log) || log.lines(chomp: true).reject { |line| line.match?(NOISE) }.last&.strip || 'no message'
    end

    def command(config, listen)
      args = [RbConfig.ruby, File.join(ROOT, 'bin', 'citron'), '--listen', listen, '--model', config.model.launch,
              '--context-size', config.context.to_s]
      args += ['--draft', config.drafter.path] if config.drafter&.path
      args += ['--mmproj', config.projector] if config.vision
      args << GPU_ENCODER.fetch(config.vision) if GPU_ENCODER.key?(config.vision)
      args
    end

    # A private Citron server for one measurement.
    class Trial
      LIVE = []

      def initialize(command, env, log)
        @command, @env, @log = command, env, log
      end

      def start
        @pid = Process.spawn(@env, *@command, in: File::NULL, out: @log, err: @log, chdir: ROOT)
        LIVE << self
        @port = @command[@command.index('--listen')+1].split(':').last.to_i
        deadline = clock+120
        until listening?
          raise Failure, failure if exited?
          raise Failure, 'the server did not start within two minutes' if clock > deadline
          sleep 0.2
        end
      end

      def chat(body)
        response = Net::HTTP.start('127.0.0.1', @port, open_timeout: 5, read_timeout: 900) do |http|
          http.post('/v1/chat/completions', JSON.generate(body), 'Content-Type' => 'application/json')
        end
        data = JSON.parse(response.body) rescue {}
        return data if response.is_a?(Net::HTTPSuccess)
        # The server answers a failed load with "Inference failed" and logs why.
        message = data['error'].is_a?(Hash) ? data.dig('error', 'message') : data['error']
        raise Failure, (Setup.raised(log) || message || failure).to_s
      rescue SystemCallError, EOFError, Net::ReadTimeout
        raise Failure, failure
      end

      def log = File.exist?(@log) ? File.read(@log) : ''

      def stop
        return unless @pid
        Process.kill('TERM', @pid) rescue nil
        deadline = clock+20
        until exited?
          if clock > deadline
            Process.kill('KILL', @pid) rescue nil
          end
          sleep 0.1
        end
        LIVE.delete(self)
      end

      private

      def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      def failure = Setup.reason(log)

      def exited?
        return true unless @pid
        @pid = nil if Process.wait(@pid, Process::WNOHANG)
        @pid.nil?
      rescue Errno::ECHILD
        @pid = nil
        true
      end

      def listening?
        Net::HTTP.start('127.0.0.1', @port, open_timeout: 1, read_timeout: 5) { |http| http.get('/v1/models').is_a?(Net::HTTPSuccess) }
      rescue SystemCallError, Net::OpenTimeout, Net::ReadTimeout, EOFError
        false
      end
    end

    def free_port = TCPServer.open('127.0.0.1', 0) { |server| server.addr[1] }

    def offload(log)
      found = log.match(/expert offload: (\d+) experts \(([\d.]+) GiB\) in system memory(?:, ([\d.]+)% of profiled routing)?/)
      Offload.new(found[1].to_i, found[2].to_f, found[3]&.to_f) if found
    end

    # Start this configuration, time the three requests, and stop it again.
    def trial(config, usage: nil)
      Dir.mktmpdir('citron-setup') do |dir|
        environment = config.model.environment.merge(usage ? {'CITRON_EXPERT_USAGE' => usage} : {})
        server = Trial.new(command(config, "127.0.0.1:#{free_port}"), environment, File.join(dir, 'log'))
        begin
          server.start
          yield if block_given?
          server.chat(WARMUP)
          runs = PROMPTS.map do |name, body|
            timings = server.chat(body.merge(seed: 7)).fetch('timings')
            [name, [timings.fetch('predicted_n')-1, 0].max, timings.fetch('predicted_ms')]
          end
          tokens, ms = runs.sum { |_, n, _| n }, runs.sum { |_, _, t| t }
          raise Failure, 'the model produced no tokens' unless tokens.positive? && ms.positive?
          rates = runs.map { |name, n, t| [name, t.positive? ? 1000*n/t : 0.0] }
          Result.new(config.drafter, 1000*tokens/ms, rates, offload(server.log), nil)
        rescue Failure, KeyError => e
          Result.new(config.drafter, nil, nil, offload(server.log), e.message)
        ensure
          server.stop
        end
      end
    end

    # Answers of this configuration to the everyday requests, as chat
    # transcripts in files under dir.
    def answers(config, dir)
      server = Trial.new(command(config, "127.0.0.1:#{free_port}"), config.model.environment, File.join(dir, 'answers.log'))
      server.start
      server.chat(WARMUP.merge(reasoning_effort: 'off'))
      EVERYDAY.each_with_index.map do |(request, think), i|
        body = {messages: [{role: 'user', content: request}], max_tokens: 320, seed: 11+i}
        body[:reasoning_effort] = 'off' unless think
        message = server.chat(body).dig('choices', 0, 'message') || {}
        text = +"<|im_start|>user\n#{request}<|im_end|>\n<|im_start|>assistant\n"
        text << "<think>\n#{message['reasoning_content']}\n</think>\n\n" unless message['reasoning_content'].to_s.empty?
        text << message['content'].to_s << "<|im_end|>\n"
        yield i+1 if block_given?
        File.join(dir, format('answer-%02d.txt', i+1)).tap { |path| File.write(path, text) }
      end
    ensure
      server&.stop
    end

    # Text for the expert map: prose, code and chat from this checkout, manual
    # pages in the languages this machine has, and the user's own files. The
    # profiler reads the start of each sample.
    module Corpus
      BYTES = 12_000
      LANGUAGES = %w[de fr es pt_BR it ru ja ko zh_CN sv pl nl tr uk cs].freeze

      module_function

      def build(dir, own: nil)
        samples = []
        add = lambda do |name, files|
          text = +''
          files.each do |file|
            break if text.bytesize >= BYTES
            piece = read(file) and text << piece << "\n"
          end
          next if text.bytesize < 2_000
          path = File.join(dir, "#{name}.txt")
          File.write(path, text.byteslice(0, BYTES).scrub(''))
          samples << path
        end
        repo = ->(*globs) { globs.flat_map { |glob| Dir.glob(File.join(ROOT, glob)).sort } }
        add.('english', repo.('README.md', 'benchmark.md', 'deps/llama.cpp/docs/*.md'))
        add.('chat', repo.('diagnostics/setup-chat.txt'))
        add.('c', repo.('src/*.c', 'ext/citron/*.c'))
        add.('ruby', repo.('lib/citron/*.rb'))
        add.('python', repo.('deps/llama.cpp/*.py', 'deps/llama.cpp/gguf-py/gguf/*.py'))
        languages.each { |language| add.("manual-#{language}", Dir.glob("/usr/share/man/#{language}/man1/*").sort) }
        groups(own_files(own), 8).each_with_index { |files, i| add.("own-#{i+1}", files) } if own
        samples
      end

      # The user's language first, then widely used ones, as far as this
      # machine has manual pages in them.
      def languages(limit = 6)
        locale = (ENV['LC_ALL'] || ENV['LC_MESSAGES'] || ENV['LANG']).to_s[/\A[a-zA-Z_]+/].to_s
        wanted = [locale, locale[/\A[a-z]+/].to_s] + LANGUAGES
        wanted.uniq.reject { |name| name.empty? || %w[C POSIX en].include?(name) }
              .select { |name| Dir.glob("/usr/share/man/#{name}/man1/*").size >= 3 }.first(limit)
      end

      def own_files(dir)
        Dir.glob(File.join(dir, '**', '*')).sort.first(4_000).select { |file| File.file?(file) && File.size(file).between?(500, 64 << 20) && read(file) }
      end

      def groups(files, count)
        return [] if files.empty?
        files.each_slice((files.size.fdiv(count)).ceil).to_a
      end

      def read(file)
        text = file.end_with?('.gz') ? Zlib::GzipReader.open(file) { |io| io.read(4 * BYTES) } : File.read(file, 4 * BYTES, mode: 'rb')
        text = text.to_s.force_encoding(Encoding::UTF_8).scrub('')
        return if text.include?("\0") || text.count("\u0080-\u{10FFFF}a-zA-Z").fdiv([text.size, 1].max) < 0.3
        file.start_with?('/usr/share/man/') ? plain(text) : text
      rescue SystemCallError, Zlib::Error, ArgumentError
        nil
      end

      # A manual page without its typesetting requests.
      def plain(roff)
        roff.each_line.filter_map do |line|
          next if line.match?(/\A[.']\s*\\"/) || line.start_with?('\"')
          line.sub(/\A[.'][A-Za-z]{1,2}\s*/, '').gsub(/\\f[A-Z]|\\f\([A-Z]{2}|\\&|\\,|\\\//, '').gsub('\-', '-')
        end.join
      end
    end

    # The n experts that these counts use least. ExpertOffload moves experts
    # to system memory in this order.
    def cold(counts, experts, n)
      (0...counts.size).sort_by { |i| [counts[i], -(i % experts), i / experts] }.first(n)
    end

    # Counts measured now, with the shipped map as a third of the weight: it
    # orders the experts that a short sample never or rarely reached.
    def blend(fresh, prior)
      return fresh unless prior && prior.sum.positive?
      return prior.dup unless fresh.sum.positive?
      weight = Rational(fresh.sum*8, prior.sum)
      fresh.zip(prior).map { |a, b| a*16 + (b*weight).round }
    end

    # The share of expert reads that reaches system memory when the n coldest
    # experts move there: for the shipped map, and for a new map that is
    # judged on each sample by the counts of the other samples only.
    def held_out(parts, prior, experts, n)
      total = parts.transpose.map(&:sum)
      reads = total.sum
      return [nil, nil] unless reads.positive?
      shipped = cold(prior, experts, n).sum { |i| total[i] }.fdiv(reads) if prior
      fresh = parts.sum do |part|
        others = total.zip(part).map { |a, b| a-b }
        cold(blend(others, prior), experts, n).sum { |i| part[i] }
      end
      [shipped, fresh.fdiv(reads)]
    end

    # Run diagnostics/expert-usage over the samples, yielding each sample's
    # own counts as it completes. Returns the counts of all of them.
    def profile(model, samples, limit, output)
      command = [RbConfig.ruby, File.join(ROOT, 'diagnostics', 'expert-usage'), model.launch, output, limit.to_s, *samples]
      names = samples.map { |sample| File.basename(sample) }
      seen = Array.new(model.layers*model.experts, 0)
      log = +''
      Open3.popen2e(model.environment, *command, chdir: ROOT) do |stdin, out, thread|
        stdin.close
        Trial::LIVE << (child = Struct.new(:pid) { def stop = (Process.kill('TERM', pid) rescue nil) }.new(thread.pid))
        out.each_line do |line|
          log << line
          found = line.match(/\A(.+): (\d+) tokens\s*\z/)
          next unless found && names.include?(found[1])
          counts = ExpertOffload.usage(model.layers, model.experts, output) or raise Failure, 'the profiler wrote no counts'
          yield found[1].delete_suffix('.txt'), found[2].to_i, counts.zip(seen).map { |a, b| a-b }
          seen = counts
        end
        Trial::LIVE.delete(child)
        raise Failure, reason(log) unless thread.value.success?
      end
      seen
    end

    def shell(path)
      path = File.expand_path(path)
      text, prefix = path, ''
      if path.start_with?(ROOT + '/')
        text = path[(ROOT.size+1)..]
      elsif path.start_with?(Dir.home + '/')
        text, prefix = path[Dir.home.size..], '$HOME'
      end
      %("#{prefix}#{text.gsub(/[\\"$`]/) { |char| "\\#{char}" }}")
    end

    def describe(config)
      model = config.model
      lines = ["model     #{model.name} (#{gib(model.bytes)})",
               "context   #{commas(config.context)} tokens"]
      lines << "images    #{config.vision ? "encoded #{ENCODER.fetch(config.vision)} with #{File.basename(config.projector)}" : 'off'}"
      measured = (config.results || []).select(&:speed).sort_by { |r| -r.speed }
      speed = measured.find { |r| r.drafter == config.drafter }&.speed
      lines << "drafter   #{config.drafter.label}#{format(', %.0f tok/s in calibration', speed) if speed}"
      others = measured.reject { |r| r.drafter == config.drafter }
      lines << "          (#{others.map { |r| format('%s: %.0f', r.drafter.label, r.speed) }.join('; ')})" unless others.empty?
      if config.offload
        lines << "experts   #{commas(config.offload.experts)} of #{commas(model.layers*model.experts)} (#{config.offload.gib} GiB) in system memory"
        lines << "          #{config.usage ? "map #{shell(config.usage).delete('"')}, made for this model" : 'the map that ships with Citron'}"
      elsif config.results
        lines << 'experts   all on the board'
      end
      lines << format('speed     %.0f tok/s with these settings', config.speed) if config.speed
      lines
    end

    def script(config, date: Time.now.strftime('%Y-%m-%d'))
      model = config.model
      files = ['"$MODEL"']
      out = ["#!/bin/bash", "# Serve #{model.name} with Citron. setup.sh wrote this on #{date};",
             '# run ./setup.sh again to change it.', '#']
      out += describe(config).map { |line| "#   #{line}".rstrip }
      out += ['#', "# LISTEN sets the address. The default, #{LISTEN}, is reachable from the",
              '# network without a password; LISTEN=127.0.0.1:9931 keeps it to this machine.',
              '# SESSIONS names the file that keeps the cached conversations from one run',
              '# to the next. It holds their tokens; SESSIONS=off keeps none.',
              '# Further arguments go to bin/citron, for example --reasoning off.',
              'cd "$(dirname "$0")" || exit 1', '', "MODEL=#{shell(model.path)}"]
      if model.linked?
        out << "SHARD=#{shell(model.shard)}"
        files << '"$SHARD"'
      end
      if model.separate_table?
        out << "TABLE=#{shell(model.table)}"
        files << '"$TABLE"'
      end
      arguments = ['--listen "${LISTEN:-' + LISTEN + '}"']
      builtin = config.drafter&.path && File.expand_path(config.drafter.path) == File.expand_path(model.launch)
      if config.drafter&.path && !builtin
        out << "DRAFT=#{shell(config.drafter.path)}"
        files << '"$DRAFT"'
      end
      if config.vision
        out << "MMPROJ=#{shell(config.projector)}"
        files << '"$MMPROJ"'
      end
      out << "USAGE=#{shell(config.usage)}" if config.usage
      sessions = self.script_name(model.name).delete_prefix('run_').delete_suffix('.sh')
      out << 'SESSIONS="${SESSIONS:-${XDG_CACHE_HOME:-$HOME/.cache}/citron/' + sessions + '.sessions}"'
      out += ['', "for file in #{files.join(' ')}; do", '    [ -f "$file" ] || { echo "missing $file" >&2; exit 1; }', 'done']
      launch = '"$MODEL"'
      if model.linked?
        launch = shell(model.link)
        out += ['', "# The second shard must be beside the model, under the model's name.", 'mkdir -p models',
                "ln -sfn \"$MODEL\" #{launch}", "ln -sfn \"$SHARD\" #{shell(model.link.sub(FIRST, SECOND))}"]
      end
      if model.separate_table?
        out += ['', '# The n-gram table to read in place of the second shard.', 'export CITRON_TABLE="${CITRON_TABLE:-$TABLE}"']
      end
      if config.usage
        out += ['', '# Which experts stay in system memory (see README, "Boards with Less Memory").',
                '[ -f "$USAGE" ] && export CITRON_EXPERT_USAGE="${CITRON_EXPERT_USAGE:-$USAGE}"']
      end
      arguments += ["--model #{launch}", "--context-size #{config.context}"]
      arguments << "--draft #{builtin ? launch : '"$DRAFT"'}" if config.drafter&.path
      arguments << '--mmproj "$MMPROJ"' if config.vision
      arguments << GPU_ENCODER.fetch(config.vision) if GPU_ENCODER.key?(config.vision)
      out += ['', 'cache=()', '[ "$SESSIONS" = off ] || cache=(--cache-file "$SESSIONS")',
              "exec bin/citron #{arguments.join(' ')} \"${cache[@]}\" \"$@\""]
      out.join("\n") + "\n"
    end

    # Questions and answers on a terminal, or through a pipe.
    class Screen
      def initialize(input = $stdin, output = $stdout)
        @in, @out = input, output
        @fancy = input.tty? && output.tty?
      end

      def page(number, title, summary = [])
        @out.print "\e[2J\e[H" if @fancy
        say
        say bold("Citron setup · page #{number} of #{PAGES} · #{title}")
        summary.each { |line| say dim("  #{line}") }
        say
      end

      def say(text = '') = @out.puts(text)
      def bold(text) = @fancy ? "\e[1m#{text}\e[0m" : text
      def dim(text) = @fancy ? "\e[2m#{text}\e[0m" : text

      def progress(text)
        @out.print text
        @out.flush
      end

      # A line that a terminal rewrites in place; elsewhere only the last
      # state of it is printed.
      def status(text, last: false)
        progress("\r\e[K#{text}") if @fancy
        say(@fancy ? '' : text) if last
      end

      def ask(prompt, default = nil)
        progress(default.to_s.empty? ? "#{prompt}: " : "#{prompt} [#{default}]: ")
        line = @in.gets or raise Quit, 'the input ended'
        line = line.strip
        say line unless @in.tty?
        raise Quit, 'stopped' if %w[q quit exit].include?(line.downcase)
        line.empty? ? default.to_s : line
      end

      def choose(prompt, options, default: 1, back: false)
        options.each_with_index { |text, i| say format('  %d) %s', i+1, text) }
        say
        loop do
          answer = ask(back ? "#{prompt} (b = back, q = quit)" : "#{prompt} (q = quit)", default)
          return :back if back && answer.downcase == 'b'
          index = Integer(answer, exception: false)
          return index-1 if index&.between?(1, options.size)
          say "  Enter a number from 1 to #{options.size}."
        end
      end

      def confirm(prompt, default)
        loop do
          answer = ask("#{prompt} (y/n)", default ? 'y' : 'n').downcase
          return true if %w[y yes].include?(answer)
          return false if %w[n no].include?(answer)
        end
      end

      def pause = ask('Press Enter to continue')
    end

    class Wizard
      STEPS = %i[model context vision calibrate experts save].freeze

      def initialize(screen = Screen.new, root: ROOT)
        @screen, @root = screen, root
        @settings = Setup.settings
        @config = Config.new
        @extra = Array(@settings['model_dirs'])
        @stopped = []
        @gpu = true
      end

      def run
        step = 0
        while step < STEPS.size
          move = send(STEPS[step])
          step = move.is_a?(Symbol) && STEPS.include?(move) ? STEPS.index(move) : step + (move == :back ? -1 : 1)
        end
      end

      private

      def say(text = '') = @screen.say(text)

      def summary
        lines = []
        lines << "model #{@config.model.name}" if @config.model
        lines << "context #{Setup.commas(@config.context)}" if @config.context
        lines << "images #{@config.vision ? ENCODER.fetch(@config.vision) : 'off'}" if @vision_chosen
        lines << "drafter #{@config.drafter.label}" if @config.drafter
        lines.empty? ? [] : [lines.join(' · ')]
      end

      def model
        loop do
          @screen.page(1, 'Model')
          found = Setup.models(Setup.model_dirs(@extra))
          say 'Which model should Citron serve? Bigger files answer better and leave less of the board free.'
          say 'No model was found in models/ yet.' if found.empty?
          say
          options = found.map do |model|
            note = if !model.table || !model.shard then ' — no second shard found in its folder, cannot run'
                   elsif model.linked? then " — with the second shard of #{File.basename(model.shard).sub(SECOND, '')}"
                   else ''
                   end
            format('%-34s %5.1f GiB%s', model.name, model.bytes.fdiv(1 << 30), note)
          end
          default = found.index { |model| model.path == @settings['model'] } || 0
          choice = @screen.choose('Model', options + ['Look in another folder'], default: default+1)
          if choice == found.size
            path = File.expand_path(@screen.ask('Folder with the model files (*-00001-of-00002.gguf)'))
            path = File.dirname(path) if File.file?(path)
            File.directory?(path) ? @extra |= [path] : (say "  #{path} is not a folder."; @screen.pause)
            next
          end
          picked = found[choice]
          unless picked.table && picked.shard
            say "  #{picked.name} needs a second shard (such as #{File.basename(picked.path).sub(FIRST, SECOND)}) in the same folder."
            @screen.pause
            next
          end
          table(picked) if picked.tables.size > 1
          Setup.link(picked)
          @config.model = picked
          Setup.remember('model' => picked.path, 'table' => picked.table, 'model_dirs' => @extra)
          return :next
        end
      end

      def table(model)
        say
        say 'Which n-gram table should it read? Every quantization of the model can read the table'
        say 'at any precision. BF16 is the exact one and Q8_0 very nearly so; a smaller table takes'
        say 'less disk and less of the memory that caches it.'
        say
        options = model.tables.map { |table| format('%-52s %-6s %5.1f GiB', table.label, table.type, table.bytes.fdiv(1 << 30)) }
        default = model.tables.index { |table| table.path == @settings['table'] } || 0
        model.table = model.tables[@screen.choose('Table', options, default: default+1)].path
      end

      def context
        @screen.page(2, 'Context size', summary)
        say 'How many tokens should a conversation hold? The attention cache takes board memory in'
        say 'proportion, and on a board smaller than the model that moves more experts to system'
        say 'memory, which costs speed.'
        say
        limit = @config.model.context
        sizes = CONTEXTS.select { |size, _| size <= limit }
        options = sizes.map do |size, label|
          note = size == 262_144 ? "  (Citron's default)" : size == limit ? "  (the model's limit)" : ''
          format('%-5s %9s tokens, about %4.1f GiB%s', label, Setup.commas(size), (size*CONTEXT_BYTES).fdiv(1 << 30), note)
        end
        default = sizes.keys.index(@settings['context']) || sizes.keys.index(262_144) || 0
        choice = @screen.choose('Context', options + ['Another size'], default: default+1, back: true)
        return :back if choice == :back
        size = if choice == sizes.size
                 loop do
                   answer = Integer(@screen.ask("Tokens, up to #{Setup.commas(limit)}").delete(',_ '), exception: false)
                   break answer if answer&.between?(1_024, limit)
                   say "  Enter a number from 1,024 to #{Setup.commas(limit)}."
                 end
               else
                 sizes.keys[choice]
               end
        @config.context = size
        Setup.remember('context' => size)
        :next
      end

      def vision
        @screen.page(3, 'Images', summary)
        say 'Should chats accept images? The model reads them through a separate vision projector.'
        say
        gpu = board[:vision_gpu]
        options = ['No images',
                   'Yes, encode them on the CPU: no board memory, 1 to 15 seconds an image',
                   gpu ? 'Yes, encode them on the GPU: about 1.1 GiB of board memory, under a second an image'
                       : 'Yes, on the GPU (not in this build: needs llama.cpp\'s Vulkan backend)',
                   gpu ? 'Yes, on the GPU with the encoder in system memory: no board memory, up to 5 seconds an image'
                       : 'Yes, on the GPU from system memory (not in this build)']
        default = {'cpu' => 2, 'gpu' => gpu ? 3 : 2, 'gpu_system' => gpu ? 4 : 2}.fetch(@settings['vision'], 1)
        loop do
          choice = @screen.choose('Images', options, default: default, back: true)
          return :back if choice == :back
          next say('  This build cannot encode on the GPU.') if choice >= 2 && !gpu
          @config.vision = [nil, :cpu, :gpu, :gpu_system][choice]
          break
        end
        @config.projector = @config.vision && projector
        @config.vision = nil unless @config.projector
        @vision_chosen = true
        Setup.remember('vision' => @config.vision.to_s, 'projector' => @config.projector || @settings['projector'])
        :next
      end

      def projector
        dirs = Setup.model_dirs(@extra + [File.dirname(@config.model.path), File.join(ROOT, 'exp')])
        loop do
          found = Setup.projectors(dirs, @settings['projector'])
          say
          say 'Which projector file?'
          choice = @screen.choose('Projector', found.map { |path| "#{File.basename(path)}  (#{File.dirname(path)})" } +
                                               ['Another file', 'No images after all'])
          return found[choice] if choice < found.size
          return nil if choice == found.size+1
          path = File.expand_path(@screen.ask('Path of the mmproj GGUF'))
          if File.file?(path)
            @settings['projector'] = path
          else
            say "  #{path} is not a file."
          end
        end
      end

      def board
        @board ||= Setup.board
      end

      # Pages four and five need the board to themselves.
      def claim_board
        running = Setup.servers
        return true if running.empty?
        say 'Citron is running and holds the board:'
        running.each { |pid, address| say "  pid #{pid}, listening on #{address}" }
        say
        choice = @screen.choose('The measurements need the board', ['Stop it now (setup does not start it again)',
                                                                     'Leave it running: skip the measurements and choose the drafter by hand'])
        return false if choice == 1
        running.each do |pid, address|
          raise Failure, "pid #{pid} did not stop" unless Setup.stop(pid)
          @stopped << address
        end
        sleep 1
        say
        true
      end

      # The drafter files live in draft/. Those that are not there yet come
      # from the Hub; one that does not arrive is left out of the timing.
      def download(dir)
        FileUtils.mkdir_p(dir)
        missing = Setup.missing_drafts(dir)
        return if missing.empty?
        say "Downloading #{missing.size} drafter file#{'s' unless missing.size == 1} (#{Setup.gib(missing.sum { |_, bytes, _| bytes })}) into draft/ from"
        say "#{DRAFT_REPO}. A download that stops goes on from there next time."
        say
        missing.each do |name, bytes, sha256|
          label = format('  %-34s %8s  ', name, Setup.gib(bytes))
          path = File.join(dir, name)
          before = File.size?("#{path}.part").to_i
          start = shown = Process.clock_gettime(Process::CLOCK_MONOTONIC)
          @screen.status("#{label}connecting")
          Setup.fetch("#{DRAFT_REPO}/resolve/main/#{name}", path, bytes: bytes, sha256: sha256) do |have|
            now = Process.clock_gettime(Process::CLOCK_MONOTONIC)
            next if now-shown < 0.25
            shown = now
            @screen.status(format('%s%3d%%  %5.1f MiB/s', label, 100*have/bytes, [have-before, 0].max.fdiv(1 << 20)/(now-start)))
          end
          @screen.status("#{label}done", last: true)
        rescue Failure => e
          @screen.status("#{label}not downloaded: #{e.message}", last: true)
        end
        say
      end

      def calibrate
        @screen.page(4, 'Drafter calibration', summary)
        say 'A drafter guesses a few tokens ahead and the model checks them in one pass. Which one is'
        say 'fastest depends on the board and on the settings so far, so each is timed on the same'
        say 'three requests (code, an explanation, plain chat) with the server\'s default sampling.'
        say 'The fastest is the one recommended; which one to use is your choice.'
        say
        draft = File.join(@root, 'draft')
        download(draft)
        dirs = [draft] + Setup.model_dirs(@extra + [File.join(ROOT, 'exp'), File.dirname(@config.model.path)])
        candidates = Setup.drafters(@config.model, dirs.uniq)
        @gpu = claim_board
        @config.results = @config.recommended = nil
        if @gpu
          @board = nil
          free, total = board[:free], Setup.board_total
          say "Board memory free: #{Setup.gib(free)}#{" of #{Setup.gib(total)}" if total}."
          say 'Another program holds part of the board, so Citron gets less of it than it could.' if total && free < 0.85*total
          say
        end
        unless @gpu
          say
          choice = @screen.choose('Drafter', candidates.map(&:label))
          @config.drafter = candidates[choice]
          return :next
        end
        first, larger = Setup.shortlist(candidates)
        say "Timing #{first.size} choices, about half a minute each."
        say
        time = lambda do |drafter|
          @screen.progress(format('  %-44s ', drafter.label))
          result = Setup.trial(@config.dup.tap { |config| config.drafter = drafter }) { @screen.progress('loading, ') }
          say(result.error ? "failed: #{result.error}" :
                format('%6.1f tok/s  (%s)', result.speed, result.runs.map { |name, rate| "#{name} #{rate.round}" }.join(', ')))
          result
        end
        results = first.map(&time)
        if results.any? { |result| result.speed && !result.offload }
          results += larger.map(&time)
        else
          larger.each { |drafter| say format('  %-44s not timed: a larger file of a drafter above, and the board is short of memory', drafter.label) }
        end
        ranked = results.select(&:speed).sort_by { |result| -result.speed }
        say
        if ranked.empty?
          say 'None of them ran with these settings. The reason is on the lines above.'
          say
          choice = @screen.choose('What now', ['Choose another context size', 'Choose another model', 'Try again'])
          return %i[context model calibrate][choice]
        end
        best = ranked.first
        if (offload = best.offload)
          say format('With the fastest, %s experts (%s GiB) are in system memory.', Setup.commas(offload.experts), offload.gib)
        else
          say 'Everything fits on the board.'
        end
        close = ranked[1] && ranked[1].speed > 0.95*best.speed
        say 'The first two are within 5%, which is the difference between two runs of the same one.' if close
        say 'A drafter that failed above does not run with these settings and is not listed.' if results.any?(&:error)
        say
        # Every drafter that may run can be chosen. One that was not timed
        # is timed when it is chosen, so that the next pages know what it costs.
        untimed = candidates-results.map(&:drafter)
        picked = nil
        until picked
          options = ranked.map.with_index { |result, i| format('%-42s %6.1f tok/s%s', result.drafter.label, result.speed, i.zero? ? '  (recommended: the fastest)' : '') } +
                    untimed.map { |drafter| format('%-42s not timed yet', drafter.label) }
          choice = @screen.choose('Drafter', options)
          if choice < ranked.size
            picked = ranked[choice]
          else
            say
            result = time.call(untimed.delete_at(choice-ranked.size))
            results << result
            say
            if result.error
              say 'It does not run with these settings. Choose another.'
              say
            else
              picked = result
            end
          end
        end
        @config.results = results
        @config.drafter, @config.offload, @config.speed = picked.drafter, picked.offload, picked.speed
        @config.recommended = picked.speed >= best.speed
        :next
      end

      def experts
        @screen.page(5, 'Expert map', summary)
        @config.usage = nil
        model = @config.model
        unless @gpu
          say 'Skipped with the measurements: Citron uses the expert map that ships with it.'
          @screen.pause
          return :next
        end
        unless @config.offload
          say 'With these settings the whole model fits on the board, so no expert has to leave it'
          say 'and there is nothing to map.'
          @screen.pause
          return :next
        end
        count = @config.offload.experts
        say format('With these settings %s of the model\'s %s experts (%s GiB) do not fit on the board and', Setup.commas(count),
                   Setup.commas(model.layers*model.experts), @config.offload.gib)
        say 'stay in system memory. The map decides which: it counts how often the model routes to'
        say 'each expert while it reads sample text, so that the least used ones are the ones to go.'
        say
        say 'It matters: a read from system memory costs about as much as fifty from the board, and the'
        say 'map that ships with Citron was made on technical text.'
        say
        choice = @screen.choose('Expert map', ['Map this model now, on its own answers to everyday requests and on text from this machine (about 4 minutes)',
                                               'The same, plus a folder of my own text, so that the map fits what I do',
                                               'Keep the map that ships with Citron'])
        return :next if choice == 2
        own = nil
        if choice == 1
          own = File.expand_path(@screen.ask('Folder with your text files', @settings['texts']))
          unless File.directory?(own)
            say "  #{own} is not a folder; mapping without it."
            own = nil
          end
          Setup.remember('texts' => own) if own
        end
        map(own)
        @screen.pause
        :next
      end

      def map(own)
        model = @config.model
        count = @config.offload.experts
        Dir.mktmpdir('citron-setup') do |dir|
          say
          @screen.progress("Writing #{EVERYDAY.size} everyday answers with the model: loading")
          samples = Setup.answers(@config, dir) { |done| @screen.progress(" #{done}") }
          say
          samples += Corpus.build(dir, own: own)
          limit = (MAP_TOKENS/samples.size).clamp(200, 2_000)
          say
          say "Counting the experts that the model uses on #{samples.size} samples of up to #{limit} tokens:"
          parts = []
          counts = Setup.profile(model, samples, limit, File.join(dir, 'usage.bin')) do |name, tokens, part|
            parts << part
            say format('  %-14s %5d tokens', name, tokens)
          end
          prior = ExpertOffload.usage(model.layers, model.experts, ExpertOffload::USAGE)
          shipped, fresh = Setup.held_out(parts, prior, model.experts, count)
          say
          say "Share of expert reads that the #{Setup.commas(count)} experts in system memory would serve on these samples"
          say '(the new map is judged on each sample without having seen it):'
          say format('  the map that ships with Citron  %5.2f%%', 100*shipped) if shipped
          say format('  the new map                     %5.2f%%', 100*fresh)
          if shipped && fresh >= shipped
            say 'The new map is no better here, so the shipped one stays.'
            return
          end
          path = File.join(ROOT, 'models', "#{model.name}.expert-usage.bin")
          FileUtils.mkdir_p(File.dirname(path))
          ExpertOffload.write_usage(path, model.layers, model.experts, Setup.blend(counts, prior))
          say
          @screen.progress('Checking the settings with the new map: loading, ')
          result = Setup.trial(@config, usage: path)
          if result.error
            say "failed: #{result.error}"
            say 'The shipped map stays.'
            File.unlink(path)
            return
          end
          say format('%.1f tok/s (%.1f before; runs differ by about 5%%).', result.speed, @config.speed)
          @config.usage, @config.offload, @config.speed = path, result.offload || @config.offload, result.speed
          recheck(path)
        end
      rescue Failure => e
        say "The mapping failed: #{e.message}"
        say 'Citron uses the map that ships with it.'
      end

      # The map changes what a drafter's guesses cost, so the runner-up of the
      # calibration is timed again. The drafter stays the user's choice: one
      # who took the recommended drafter is told when the map recommends the
      # other, and decides. One who chose another drafter is not asked again.
      def recheck(path)
        return unless @config.recommended
        runner = @config.results.select { |result| result.speed && result.drafter != @config.drafter }.max_by(&:speed) or return
        @screen.progress("Checking the runner-up, #{runner.drafter.label}: loading, ")
        result = Setup.trial(@config.dup.tap { |config| config.drafter = runner.drafter }, usage: path)
        return say("failed: #{result.error}") if result.error
        unless result.speed > 1.05*@config.speed
          say format('%.1f tok/s: %s is still the one recommended.', result.speed, @config.drafter.label)
          return
        end
        say format('%.1f tok/s: more than 5%% faster than %s with the new map.', result.speed, @config.drafter.label)
        say
        options = [format('%-42s %6.1f tok/s  (recommended now)', runner.drafter.label, result.speed),
                   format('%-42s %6.1f tok/s  (your choice on page 4)', @config.drafter.label, @config.speed)]
        return unless @screen.choose('Drafter', options).zero?
        @config.drafter, @config.offload, @config.speed = runner.drafter, result.offload || @config.offload, result.speed
      end

      def save
        @screen.page(6, 'Run script')
        Setup.describe(@config).each { |line| say "  #{line}" }
        say
        name = Setup.script_name(@config.model.name)
        loop do
          name = @screen.ask('Save as', name)
          name += '.sh' unless name.end_with?('.sh')
          break unless name.include?('/')
          say '  The script belongs beside bin/, so give a name without a folder.'
        end
        path = File.join(@root, name)
        if File.exist?(path) && !@screen.confirm("#{name} exists. Replace it?", true)
          say 'Nothing was saved.'
          return :next
        end
        File.write(path, Setup.script(@config))
        File.chmod(0o755, path)
        say
        say "Saved. Start the server with ./#{name}"
        @stopped.each { |address| say "The server that setup stopped (on #{address}) is not running any more." }
        if @gpu && @screen.confirm('Start it now?', false)
          say
          Dir.chdir(ROOT)
          exec(path)
        end
        :next
      end
    end

    def run
      wizard = Wizard.new
      at_exit { Trial::LIVE.dup.each(&:stop) }
      wizard.run
    rescue Quit => e
      warn "\nsetup: #{e.message}; nothing further was changed."
      exit 1
    rescue Failure => e
      warn "\nsetup: #{e.message}"
      exit 1
    rescue Interrupt
      warn "\nsetup: interrupted"
      exit 130
    end
  end
end

Citron::Setup.run if $PROGRAM_NAME == __FILE__
