require 'digest'
require 'etc'
require_relative 'native'
require_relative 'gguf'

module Citron
  # Images in a prompt. llama.cpp's mtmd library turns an image into one
  # embedding per patch. Each patch then travels through the token
  # stream as an ID above the vocabulary that names its image and its place in
  # it, so that prompts compare and cache the way text does.
  class Vision
    BASE = 1 << 30
    PATCHES = 1 << 14
    # Encoded images are kept for later turns of a conversation.
    BUDGET = 512 << 20

    Image = Struct.new(:number, :columns, :rows, :advance, :embeddings, :before, :after) do
      def patches = columns*rows
    end

    def self.image?(id) = id >= BASE

    attr_reader :token, :width

    # `gpu` encodes images on the board, which is faster and takes its
    # memory. With :system the board only computes: the encoder's weights and
    # buffers stay in system memory and cross the bus, which is slower than
    # the board's memory and faster than the CPU.
    def initialize(path, model, threads: [Etc.nprocessors/2,1].max, gpu: false)
      projector = GGUF.new(path)
      meta = projector.metadata
      raise ArgumentError, "#{path} is not a vision projector" unless meta['general.architecture'] == 'clip' && meta['clip.has_vision_encoder']
      @width = model.metadata.fetch('qwen4exp.embedding_length')
      raise ArgumentError, 'the vision projector does not match the model' unless meta['clip.vision.projection_dim'] == @width
      # Pairs of the rotary prefix take turns among three positions.
      rotary = model.metadata.fetch('qwen4exp.rope.dimension_count')/2
      sections = model.metadata['qwen4exp.rope.dimension_sections']
      raise ArgumentError, 'unsupported M-RoPE sections' unless
        sections && sections.first(3) == [(rotary+2)/3,(rotary+1)/3,rotary/3] && sections.drop(3).all?(&:zero?)
      # Image rows hash into the per-layer embeddings as this token does.
      @token = model.metadata.fetch('qwen4exp.ple.image_token_id')
      # llama.cpp's Vulkan backend reads this when it first opens the board.
      ENV['GGML_VK_PREFER_HOST_MEMORY'] = '1' if gpu == :system
      @context = VisionNative.open(path,model.path,threads,gpu ? true : false)
      @images = {}
      @numbers = []
      @recent = []
      @lock = Mutex.new
    end

    # The image in `bytes` (PNG, JPEG, ...). An image keeps its number for as
    # long as Citron runs, so that a later turn finds its patches in a cached
    # prompt; its embeddings may be dropped and are then computed again.
    def encode(bytes) = @lock.synchronize { encode_locked(bytes) }

    # Replace the image token of each image content part in a tokenized
    # prompt with the patches of the next image.
    def splice(ids, images)
      images = images.map { |bytes| encode(bytes) }
      result = []
      ids.each_with_index do |id,i|
        next result << id unless id == @token
        image = images.shift
        raise ArgumentError, 'the prompt holds an image token without an image' unless
          image && result.last(image.before.size) == image.before && ids[i+1,image.after.size] == image.after
        first = BASE+image.number*PATCHES
        result.concat((first...first+image.patches).to_a)
      end
      raise ArgumentError, 'the prompt lost an image' unless images.empty?
      result
    end

    private def encode_locked(bytes)
      key = Digest::SHA256.digest(bytes)
      image = @images[key]
      unless image&.embeddings
        embeddings, columns, rows, advance, before, after = VisionNative.encode(@context,bytes,@width)
        raise ArgumentError, 'image is too large' if columns*rows > PATCHES
        if image
          raise 'image geometry changed' unless [image.columns,image.rows] == [columns,rows]
        else
          raise RangeError, 'too many images' if (@numbers.size+1)*PATCHES > 2**32-BASE
          image = Image.new(@numbers.size,columns,rows,advance,nil,before.freeze,after.freeze)
          @images[key] = image
          @numbers << image
        end
        image.embeddings = embeddings.freeze
      end
      @recent.delete(image)
      @recent << image
      evict
      image
    end

    # The image and patch that an ID above the vocabulary names.
    def resolve(id)
      image = @numbers[(id-BASE)/PATCHES]
      patch = (id-BASE)%PATCHES
      raise ArgumentError, 'the prompt refers to an unknown image' unless image && patch < image.patches
      [image,patch]
    end

    # The embedding of one patch, as little-endian floats.
    def embedding(image,patch)
      raise ArgumentError, 'the image is no longer held' unless image.embeddings
      image.embeddings.byteslice(patch*@width*4,@width*4)
    end

    # Token IDs with every image patch replaced by the image token.
    def plain(ids) = ids.map { |id| Vision.image?(id) ? @token : id }

    def close
      VisionNative.close(@context) if @context
      @context = nil
    end

    private

    def evict
      held = @recent.sum { |image| image.embeddings.bytesize }
      while held > BUDGET && @recent.size > 1
        image = @recent.shift
        held -= image.embeddings.bytesize
        image.embeddings = nil
      end
    end

    public

    # Maps cache slots to M-RoPE positions. Text advances every position by
    # one per slot. An image holds one slot per patch at a single temporal
    # position, numbers its rows and columns from there, and advances the
    # positions after it by the longer side of its grid.
    class Positions
      Span = Struct.new(:slot, :patches, :columns, :time, :advance)

      def initialize = @spans = []

      # Forget the images at or after a slot, for a context cut back to it.
      def truncate(slot) = @spans.reject! { |span| span.slot >= slot }

      # Start over from the tokens of a context.
      def rebuild(tokens, vision)
        @spans = []
        slot = 0
        while (slot = (slot...tokens.size).find { |i| Vision.image?(tokens[i]) })
          image, patch = vision.resolve(tokens[slot])
          raise ArgumentError, 'an image must enter the context from its first patch' unless patch.zero?
          @spans << Span.new(slot,image.patches,image.columns,time(slot),image.advance)
          slot += image.patches
        end
      end

      # Six words per row for the slots from `slot`: the row's temporal,
      # vertical and horizontal position, then those of the row three slots
      # earlier. An image is noted where its first patch appears.
      def rows(slot, ids, vision)
        words = []
        ids.each_with_index do |id,i|
          at = slot+i
          if Vision.image?(id)
            image, patch = vision.resolve(id)
            span = @spans.reverse_each.find { |s| s.slot <= at && at < s.slot+s.patches }
            unless span
              raise ArgumentError, 'an image must enter the context from its first patch' unless patch.zero?
              @spans << (span = Span.new(at,image.patches,image.columns,time(at),image.advance))
            end
            raise ArgumentError, 'image patches out of order' unless at-span.slot == patch
          end
          words.concat(triple(at), at >= 3 ? triple(at-3) : [0,0,0])
        end
        words.pack('L<*')
      end

      def triple(slot)
        @spans.reverse_each do |span|
          next if span.slot > slot
          break unless slot < span.slot+span.patches
          patch = slot-span.slot
          return [span.time,span.time+patch/span.columns,span.time+patch%span.columns]
        end
        t = time(slot)
        [t,t,t]
      end

      private

      # The temporal position of a slot outside every image.
      def time(slot)
        slot - @spans.sum { |span| span.slot+span.patches <= slot ? span.patches-span.advance : 0 }
      end
    end
  end
end
