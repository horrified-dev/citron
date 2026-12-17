require 'fileutils'

module Citron
  # The turns that this server generated, each as the tokens it was generated
  # as. A client returns a turn as text and often without its reasoning; the
  # model then reads a history in which it never reasoned, and the rows cached
  # for the turn no longer fit the prompt. A turn that is found here goes back
  # into the prompt exactly as it was generated.
  class Recall
    # The digest of a turn's reasoning as the client was sent it, and the
    # tokens after the turn's `<think>`, packed.
    Turn = Struct.new(:reasoning, :packed) do
      def tokens = packed.unpack('L*')
      def bytes = packed.bytesize + 64
    end
    LIMIT = 64 << 20
    # A file of turns opens with this line.
    STORE = "citron turns 1\n"

    # `store` names a file that keeps the turns from one run to the next.
    # Tokens mean the same only under one vocabulary, which `stamp` names.
    def initialize(store = nil, stamp: '', limit: LIMIT)
      @store, @stamp, @limit = store, stamp, limit
      @turns = {}
      @bytes = 0
      # Requests look turns up while another one generates.
      @lock = Mutex.new
      restore if @store
    end

    def size = @turns.size

    # The turn of this key. One that is used stays longest.
    def [](key)
      @lock.synchronize do
        turn = @turns.delete(key)
        @turns[key] = turn if turn
      end
    end

    def remember(key, reasoning, tokens)
      turn = Turn.new(reasoning, tokens.pack('L*'))
      @lock.synchronize do
        forget(key)
        next if turn.bytes > @limit
        @turns[key] = turn
        @bytes += turn.bytes
        forget(@turns.each_key.first) while @bytes > @limit
      end
    end

    def save
      turns = @lock.synchronize { @turns.map { |key,turn| [key,turn.reasoning,turn.packed] } }
      return unless @store && !turns.empty?
      FileUtils.mkdir_p(File.dirname(@store))
      temporary = "#{@store}.#{Process.pid}"
      File.open(temporary,'wb',0o600) do |file|
        file.write(STORE,@stamp,"\n")
        Marshal.dump(turns,file)
      end
      File.rename(temporary,@store)
    rescue StandardError => e
      warn "citron: the turns were not kept: #{e.message}"
      File.delete(temporary) if temporary && File.exist?(temporary)
    end

    private

    def forget(key)
      turn = @turns.delete(key)
      @bytes -= turn.bytes if turn
    end

    def restore
      entries = File.open(@store,'rb') { |file| Marshal.load(file) if file.gets == STORE && file.gets&.chomp == @stamp }
      return warn("citron: #{@store} is from another vocabulary and was not read") unless entries
      entries.each do |key,reasoning,packed|
        next unless key.is_a?(String) && packed.is_a?(String) && (reasoning.nil? || reasoning.is_a?(String))
        @turns[key] = Turn.new(reasoning,packed)
        @bytes += @turns[key].bytes
      end
      forget(@turns.each_key.first) while @bytes > @limit
    rescue Errno::ENOENT
      nil
    rescue StandardError => e
      warn "citron: #{@store} was not read: #{e.message}"
    end
  end
end
