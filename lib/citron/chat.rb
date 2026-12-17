require 'digest'
require 'json'
require 'securerandom'
require_relative 'sampling'

module Citron
  # Text turns and function calls in the Qwen4 GGUF chat template.
  class Chat
    # An image content part, as the GGUF chat template renders it.
    IMAGE = '<|vision_start|><|image_pad|><|vision_end|>'
    # An assistant turn of the prompt: its place among the messages, the key
    # that names it, and the digest of the reasoning that came with it, if
    # any did.
    Turn = Struct.new(:index, :key, :reasoning)

    # The white space that Python's `str.strip` takes off, which is what the
    # Qwen4 tokenizer trims an assistant turn's text and reasoning with.
    SPACE = /[\t\n\v\f\r\u001c-\u001f \u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+/
    def self.lstrip(text) = text.sub(/\A#{SPACE}/, '')
    def self.rstrip(text) = text.sub(/#{SPACE}\z/, '')
    def self.strip(text) = rstrip(lstrip(text))

    # JSON as Python's `json.dumps` writes it, with a space after each comma
    # and colon. The tokenizer that Qwen4 was trained with writes tools and
    # argument values this way.
    def self.dumps(value)
      case value
      when Hash then "{#{value.map { |k,v| "#{JSON.generate(k.to_s)}: #{dumps(v)}" }.join(', ')}}"
      when Array then "[#{value.map { |v| dumps(v) }.join(', ')}]"
      when Float then value.to_s.sub(/\.0(?=e)/,'')
      else JSON.generate(value)
      end
    end

    # `images` holds the bytes of the prompt's images in order, after `prompt`,
    # and `turns` its assistant turns whose reasoning is kept.
    attr_reader :tools, :images, :turns

    # `preserve: false` drops the reasoning of the turns before the last user
    # turn, as `preserve_thinking=false` does in the Qwen4 tokenizer.
    def initialize(messages, tools, choice, images: false, preserve: true)
      @accept_images = images
      @preserve = preserve
      @images = []
      @turns = []
      raise ArgumentError, 'messages must be a nonempty array' unless messages.is_a?(Array) && !messages.empty?
      raise ArgumentError, 'tool_choice must be auto or none' unless %w[auto none].include?(choice)
      raise ArgumentError, 'tools must be an array' unless tools.is_a?(Array)
      @messages = messages
      @tools = choice == 'none' ? [] : tools
      @schemas = @tools.to_h do |tool|
        f = tool['function'] if tool.is_a?(Hash) && tool['type'] == 'function'
        raise ArgumentError, 'expected a function tool definition' unless f.is_a?(Hash) && identifier?(f['name'])
        params = f.fetch('parameters', {})
        raise ArgumentError, 'expected function parameters schema' unless params.is_a?(Hash) && params.fetch('properties',{}).is_a?(Hash)
        [f['name'],params.fetch('properties',{})]
      end
    end

    # The system turns that open the conversation, after the header.
    def preamble
      @messages.take_while { |msg| msg.is_a?(Hash) && %w[system developer].include?(msg['role']) }.size
    end

    # The prompt as text. A server tokenizes its `segments`.
    def prompt(sampling) = segments(sampling).map(&:first).join

    # The prompt in the pieces that the Qwen4 tokenizer encodes one at a time,
    # each with whether control tokens are read in it. They are read in the
    # marks of the protocol and not in the data. The text of a message can
    # then never become a control token, whatever it says, and the pieces
    # give the token ids that the model was trained on; one pass over the
    # whole text gives other ids where data meets a mark.
    def segments(sampling)
      @images = []
      parts = []
      mark = ->(text) { parts << [text,true] unless text.empty? }
      data = ->(text) { parts << [text,false] unless text.empty? }
      effort = sampling.reasoning || Sampling::DEFAULT_EFFORT
      mark.("<|im_start|>system\n")
      data.("Reasoning effort is set to #{effort}.")
      unless @tools.empty?
        mark.("\n\n")
        mark.("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" \
              "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
        @tools.each do |tool|
          data.(Chat.dumps(tool))
          mark.("\n")
        end
        mark.("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
        mark.("<tool_call>\n")
        data.("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
        mark.('</tool_call>')
      end
      mark.("<|im_end|>\n")
      # Without `preserve`, reasoning survives on and after the last user turn.
      last_user = @preserve ? nil : @messages.rindex { |msg| msg.is_a?(Hash) && msg['role'] == 'user' }
      # What a client sees of the conversation so far: every turn without its reasoning.
      thread = Digest::SHA256.new
      @turns = []
      @messages.each_with_index do |msg,index|
        raise ArgumentError, 'invalid chat message' unless msg.is_a?(Hash) && %w[system developer user assistant tool].include?(msg['role'])
        role = msg['role'] == 'developer' ? 'system' : msg['role']
        seen = @images.size
        content = content_parts(msg['content'], role)
        mark.("<|im_start|>#{role}\n")
        if role == 'assistant'
          calls = (msg['tool_calls'] || []).tap { |list| raise ArgumentError, 'tool_calls must be an array' unless list.is_a?(Array) }.map { |call| call_body(call) }
          trim(content)
          body = content.map(&:first).join + calls.map { |call| "<tool_call>\n#{call}</tool_call>" }.join
          kept = last_user.nil? || index >= last_user
          reasoning = kept ? reasoning_text(msg) : ''
          @turns << Turn.new(index, Chat.key(thread,body), (Digest::SHA256.digest(reasoning) unless reasoning.empty?)) if kept
          mark.('<think>')
          data.(reasoning)
          mark.('</think>')
          parts.concat(content.reject { |text,_| text.empty? })
          calls.each do |call|
            mark.("<tool_call>\n")
            data.(call)
            mark.('</tool_call>')
          end
          mark.('<|im_end|>')
          mark.("\n")
        else
          parts.concat(content)
          body = content.map(&:first).join
          body += "\n" if role == 'tool'
          mark.(role == 'tool' ? "\n<|im_end|>\n" : "<|im_end|>\n")
        end
        thread << "<|im_start|>#{role}\n#{body}<|im_end|>\n"
        @images.drop(seen).each { |bytes| thread << Digest::SHA256.digest(bytes) }
      end
      @thread = thread
      mark.("<|im_start|>assistant\n")
      mark.('<think>')
      mark.('</think>') if effort == 'off'
      parts
    end

    # Names a turn by the conversation before it and by what a client sees of
    # the turn itself: its text and its calls, without its reasoning.
    def self.key(thread, body) = Digest::SHA256.digest(thread.digest + body.b)

    # The key that the turn answering the last prompt has when a client
    # returns it, from the text and the calls that the client was sent.
    def answer_key(content, calls)
      Chat.key(@thread, Chat.strip(content) + calls.map { |call| "<tool_call>\n#{call_body(JSON.parse(JSON.generate(call)))}</tool_call>" }.join)
    end

    def parse_call(text)
      match = /\A\s*<function=([^>\n]+)>\s*(.*?)\s*<\/function>\s*\z/m.match(text)
      return unless match && (properties = @schemas[match[1]])
      args = {}
      rest = match[2]
      until rest.empty?
        param = /\A<parameter=([^>\n]+)>\n?(.*?)\n?<\/parameter>\s*/m.match(rest)
        return unless param
        key, val = param.captures
        schema = properties[key]
        if schema.is_a?(Hash) && schema['type'] && schema['type'] != 'string'
          begin
            val = JSON.parse(val)
          rescue JSON::ParserError
            # Some schemas allow either strings or other JSON values.
          end
        end
        args[key] = val
        rest = param.post_match
      end
      {id: "call_#{SecureRandom.hex(10)}", type: 'function', function: {name: match[1], arguments: JSON.generate(args)}}
    end

    private

    def identifier?(s) = s.is_a?(String) && !s.empty? && !s.match?(/[<>\r\n]/)

    # The inner text of a turn's think block. Clients name the field
    # `reasoning_content` or `reasoning`, and send a string or text parts.
    def reasoning_text(msg)
      value = msg.key?('reasoning_content') ? msg['reasoning_content'] : msg['reasoning']
      text = case value
             when nil then ''
             when String then value
             when Array
               value.map do |part|
                 next part if part.is_a?(String)
                 raise ArgumentError, 'expected reasoning text' unless part.is_a?(Hash) && [nil,'text'].include?(part['type'])
                 part.fetch('text','').to_s
               end.join
             else raise ArgumentError, 'expected reasoning text'
             end
      Chat.strip(text)
    end

    # The content of a message in pieces: each text part is data, and an
    # image part is the mark that its patches take the place of.
    def content_parts(value, role)
      value = '' if value.nil? && role == 'assistant'
      return [[text(value),false]].reject { |part,_| part.empty? } unless value.is_a?(Array)
      value.filter_map do |part|
        raise ArgumentError, 'expected a text or image content part' unless part.is_a?(Hash)
        case part['type']
        when 'text' then [text(part['text']),false] unless part['text'] == ''
        when 'image_url'
          image(part['image_url'])
          [IMAGE,true]
        else raise ArgumentError, 'expected a text or image content part'
        end
      end
    end

    def text(value)
      raise ArgumentError, 'expected text message content' unless value.is_a?(String)
      value
    end

    # Take the white space off the two ends of an assistant turn's text, up
    # to an image. A turn is generated without it, and returns with it only
    # by a client's doing.
    def trim(content)
      content.each do |part|
        break if part.last
        part[0] = Chat.lstrip(part.first)
        break unless part.first.empty?
      end
      content.reverse_each do |part|
        break if part.last
        part[0] = Chat.rstrip(part.first)
        break unless part.first.empty?
      end
    end

    def image(source)
      raise ArgumentError, 'image input needs a vision projector (--mmproj)' unless @accept_images
      url = source['url'] if source.is_a?(Hash)
      match = %r{\Adata:image/[a-z0-9.+-]+;base64,}i.match(url) if url.is_a?(String)
      raise ArgumentError, 'expected an image as a base64 data URL' unless match
      @images << match.post_match.unpack1('m0')
    rescue ArgumentError => e
      raise e unless e.message == 'invalid base64'
      raise ArgumentError, 'expected an image as a base64 data URL'
    end

    # What stands between the marks of a call: its function and parameters.
    def call_body(call)
      f = call['function'] if call.is_a?(Hash) && call['type'] == 'function'
      raise ArgumentError, 'invalid assistant tool call' unless f.is_a?(Hash) && identifier?(f['name'])
      args = f['arguments']
      args = JSON.parse(args) if args.is_a?(String)
      raise ArgumentError, 'function arguments must be a JSON object' unless args.is_a?(Hash)
      result = +"<function=#{f['name']}>\n"
      args.each do |key,value|
        raise ArgumentError, 'invalid parameter name' unless identifier?(key)
        result << "<parameter=#{key}>\n#{value.is_a?(String) ? value : Chat.dumps(value)}\n</parameter>\n"
      end
      result << "</function>\n"
    end
  end
end
