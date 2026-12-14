require 'json'
require 'securerandom'
require_relative 'sampling'

module Citron
  # Text turns and function calls in the Qwen4 GGUF chat template.
  class Chat
    # An image content part, as the GGUF chat template renders it.
    IMAGE = '<|vision_start|><|image_pad|><|vision_end|>'

    # `images` holds the bytes of the prompt's images in order, after `prompt`.
    attr_reader :tools, :images

    def initialize(messages, tools, choice, images: false)
      @accept_images = images
      @images = []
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

    def prompt(sampling)
      @images = []
      header = "<|im_start|>system\nReasoning effort is set to #{Sampling::DEFAULT_EFFORT}."
      unless @tools.empty?
        header << "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        header << "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        @tools.each { |tool| header << "#{checked(JSON.generate(tool))}\n" }
        header << "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        header << "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
      end
      turns = @messages.map do |msg|
        raise ArgumentError, 'invalid chat message' unless msg.is_a?(Hash) && %w[system developer user assistant tool].include?(msg['role'])
        role = msg['role'] == 'developer' ? 'system' : msg['role']
        content = msg['content']
        if content.is_a?(Array)
          # Text parts between two images form one run of text.
          runs = [+'']
          content.each do |part|
            raise ArgumentError, 'expected a text or image content part' unless part.is_a?(Hash)
            case part['type']
            when 'text'
              raise ArgumentError, 'expected text message content' unless part['text'].is_a?(String)
              runs.last << part['text']
            when 'image_url'
              image(part['image_url'])
              runs << +''
            else
              raise ArgumentError, 'expected a text or image content part'
            end
          end
          content = runs.map { |text| checked(text) }.join(IMAGE)
        else
          content = '' if content.nil? && role == 'assistant' && msg['tool_calls'].is_a?(Array)
          content = checked(content)
        end
        if role == 'assistant'
          content = "<think>#{checked(msg.fetch('reasoning_content','')).strip}</think>#{content.strip}"
          calls = msg.fetch('tool_calls', [])
          raise ArgumentError, 'tool_calls must be an array' unless calls.is_a?(Array)
          calls.each { |call| content << render_call(call) }
        elsif role == 'tool'
          content += "\n"
        end
        "<|im_start|>#{role}\n#{content}<|im_end|>\n"
      end
      sampling.format_prompt(header + "<|im_end|>\n" + turns.join)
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

    def checked(text)
      raise ArgumentError, 'expected text message content' unless text.is_a?(String)
      raise ArgumentError, 'message contains a reserved turn delimiter' if text.match?(/<\|(?:im_start|im_end|endoftext)\|>/)
      # With a vision projector, these tokens stand for the request's images.
      raise ArgumentError, 'message contains a reserved image token' if @accept_images && text.match?(/<\|(?:vision_start|vision_end|image_pad|video_pad)\|>/)
      text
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

    def render_call(call)
      f = call['function'] if call.is_a?(Hash) && call['type'] == 'function'
      raise ArgumentError, 'invalid assistant tool call' unless f.is_a?(Hash) && identifier?(f['name'])
      args = f['arguments']
      args = JSON.parse(args) if args.is_a?(String)
      raise ArgumentError, 'function arguments must be a JSON object' unless args.is_a?(Hash)
      result = "<tool_call>\n<function=#{f['name']}>\n"
      args.each do |key,value|
        raise ArgumentError, 'invalid parameter name' unless identifier?(key)
        result << "<parameter=#{key}>\n#{checked(value.is_a?(String) ? value : JSON.generate(value))}\n</parameter>\n"
      end
      result + "</function>\n</tool_call>"
    end
  end
end
