require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citron'

class ReadAheadTest < Minitest::Test
  Tensor = Citron::GGUF::Tensor
  MIB = 1 << 20

  # F32 tensors of the given sizes, one after another from offset 4096.
  def tensors(*mib)
    at = 4096
    mib.map { |n| Tensor.new("t#{at}", [n * MIB / 4], 'F32', at).tap { at += n * MIB } }
  end

  # A reader that records what it was asked for and takes `seconds` to read it.
  def ahead(list, seconds: 1, **options)
    asked = Queue.new
    Tempfile.create('weights') do |file|
      reader = Citron::Weights::ReadAhead.new(file.path, list, readers: 1, **options) do |_, offset, bytes, _|
        asked << [offset, bytes]
        sleep seconds if seconds < 1
      end
      yield reader, asked
      reader.stop
    end
    asked
  end

  def test_it_reads_the_tensors_in_order_and_in_pieces
    list = tensors(1, 18, 2)
    ahead(list, seconds: 0.02) do |_, asked|
      pieces = 5.times.map { asked.pop }
      assert_equal [[4096, MIB], [4096 + MIB, 8 * MIB], [4096 + 9 * MIB, 8 * MIB], [4096 + 17 * MIB, 2 * MIB], [4096 + 19 * MIB, 2 * MIB]], pieces
    end
  end

  def test_it_stays_a_bounded_distance_ahead_of_the_loader
    list = tensors(8, 8, 8, 8)
    asked = ahead(list, seconds: 0.02, lead: 12 * MIB) do |reader, asked|
      assert_equal [list[0].offset, list[1].offset], 2.times.map { asked.pop.first }
      sleep 0.1
      assert asked.empty?, 'a third tensor was read before the loader had read the first'
      reader.passed(list[0])
      assert_equal list[2].offset, asked.pop.first
    end
    assert asked.empty?
  end

  def test_a_file_in_the_page_cache_is_only_sampled
    list = tensors(*[8] * 40)
    # Pieces that come at once count as cached: one in sixteen is tried.
    asked = ahead(list, seconds: 0) { |_, asked| sleep 0.05 until asked.size >= 3 }
    assert_equal [0, 16, 32].map { |i| list[i].offset }, asked.size.times.map { asked.pop.first }
  end

  def test_a_failed_read_is_not_an_error
    Tempfile.create('weights') do |file|
      reader = Citron::Weights::ReadAhead.new(file.path, tensors(1)) { raise Errno::EIO }
      reader.stop
    end
  end
end
