module Kino::AAC
  # Pure-Crystal streaming LOAS/LATM (`AudioSyncStream` / `AudioMuxElement`)
  # MPEG-4 AAC decoder operating on any Crystal `IO` (seekable or non-seekable).
  #
  # Synchronizes on 11-bit LOAS `0x2B7` headers, parses `StreamMuxConfig`,
  # extracts bit-unaligned `PayloadMux` raw AAC frames, and streams interleaved
  # `Float32` PCM samples in `[-1.0, 1.0]` via `#read`.
  class LATMDecoder
    getter channels : Int32 = 0
    getter current_frame : Int64 = 0_i64

    @io : IO
    @start_offset : Int64? = nil
    @frame_decoder : FrameDecoder

    @has_config : Bool = false
    @audio_mux_version : Int32 = 0
    @num_sub_frames : Int32 = 1
    @frame_length_type : Int32 = 0
    @fixed_frame_length : Int32 = 0
    @other_data_present : Bool = false
    @other_data_len_bits : Int32 = 0

    @pending_reader : BitReader? = nil
    @pending_subframes : Int32 = 0

    @pcm_buf : Slice(Float32)
    @pcm_frames : Int32 = 0
    @pcm_cursor : Int32 = 0
    @eof : Bool = false

    @mux_buf = Bytes.new(8192, 0_u8)
    @raw_frame_buf = Bytes.new(4096, 0_u8)

    def initialize(@io : IO)
      @start_offset = begin
        @io.pos.to_i64
      rescue IO::Error
        nil
      end

      config : AudioSpecificConfig? = nil
      reader : BitReader? = nil

      loop do
        payload = read_next_loas_packet!
        raise Error.new("Not a valid LOAS/LATM AAC stream") unless payload

        pkt_reader = BitReader.new(payload)
        use_same_mux = pkt_reader.read_bit == 1
        next if use_same_mux

        config = parse_stream_mux_config(pkt_reader)
        reader = pkt_reader
        break
      end

      asc = config || raise Error.new("Not a valid LOAS/LATM AAC stream")
      @frame_decoder = FrameDecoder.new(asc)
      @channels = @frame_decoder.channels
      @pcm_buf = Slice(Float32).new(FrameDecoder::SBR_FRAME_SAMPLES * @channels, 0_f32)
      @pending_reader = reader
      @pending_subframes = @num_sub_frames
    end

    def sample_rate : Int32
      @frame_decoder.sample_rate
    end

    # Seeks to zero-based PCM frame *frame* (requires a seekable `IO`).
    def seek(frame : Int64) : Nil
      raise ArgumentError.new("AAC seek frame must be non-negative") if frame < 0
      start = @start_offset || raise Error.new("Cannot seek non-seekable LATM stream")
      @io.pos = start
      reset_stream_state!

      while @current_frame < frame
        break unless decode_next_block!
        avail = @pcm_frames - @pcm_cursor
        skip = (frame - @current_frame) < avail ? (frame - @current_frame).to_i32 : avail
        @pcm_cursor += skip
        @current_frame += skip
      end
    end

    # Decodes up to `buffer.size // channels` interleaved `Float32` PCM frames
    # into *buffer* (values in `[-1.0, 1.0]`). Returns frames written (`0` at EOF).
    def read(buffer : Slice(Float32)) : Int32
      unless buffer.size % @channels == 0
        raise ArgumentError.new("Output buffer size must be a multiple of channels (#{@channels})")
      end
      requested = buffer.size // @channels
      return 0 if requested == 0

      written = 0
      while written < requested
        if @pcm_cursor >= @pcm_frames
          break unless decode_next_block!
        end
        avail = @pcm_frames - @pcm_cursor
        take = avail < (requested - written) ? avail : (requested - written)
        count = take * @channels
        buffer[written * @channels, count].copy_from(@pcm_buf[@pcm_cursor * @channels, count])
        @pcm_cursor += take
        written += take
      end
      @current_frame += written
      written
    end

    private def reset_stream_state! : Nil
      @frame_decoder.reset
      @pending_reader = nil
      @pending_subframes = 0
      @pcm_frames = 0
      @pcm_cursor = 0
      @current_frame = 0_i64
      @eof = false
    end

    private def decode_next_block! : Bool
      return false if @eof

      loop do
        reader = @pending_reader
        if reader && @pending_subframes > 0
          payload = read_subframe_payload(reader)
          @pending_subframes -= 1
          if @pending_subframes == 0
            @pending_reader = nil
          end
          next unless payload

          needed = @frame_decoder.frame_samples * @channels
          if @pcm_buf.size < needed
            @pcm_buf = Slice(Float32).new(needed, 0_f32)
          end
          decoded = @frame_decoder.decode_frame(payload, @pcm_buf)
          if decoded.size > @pcm_buf.size
            @pcm_buf = decoded
          end
          @pcm_frames = decoded.size // @channels
          @pcm_cursor = 0
          return true
        end

        @pending_reader = nil
        mux_payload = read_next_loas_packet!
        unless mux_payload
          @eof = true
          return false
        end

        pkt_reader = BitReader.new(mux_payload)
        next if pkt_reader.bits_remaining < 1

        use_same_mux = pkt_reader.read_bit == 1
        unless use_same_mux
          parse_stream_mux_config(pkt_reader)
        end
        next unless @has_config

        @pending_reader = pkt_reader
        @pending_subframes = @num_sub_frames
      end
    end

    private def read_subframe_payload(reader : BitReader) : Bytes?
      mux_slot_len = read_payload_length_info(reader)
      return if mux_slot_len <= 0 || reader.bits_remaining < mux_slot_len * 8

      @raw_frame_buf = Bytes.new(mux_slot_len, 0_u8) if mux_slot_len > @raw_frame_buf.size
      dst = @raw_frame_buf.to_unsafe
      mux_slot_len.times do |idx|
        dst[idx] = reader.read_bits(8).to_u8
      end
      @raw_frame_buf[0, mux_slot_len]
    end

    private def read_payload_length_info(reader : BitReader) : Int32
      case @frame_length_type
      when 0
        total = 0
        loop do
          return 0 if reader.bits_remaining < 8
          tmp = reader.read_bits(8).to_i
          total += tmp
          break if tmp != 255
        end
        total
      when 1
        @fixed_frame_length
      else
        reader.bits_remaining // 8
      end
    end

    private def parse_stream_mux_config(reader : BitReader) : AudioSpecificConfig
      @audio_mux_version = reader.read_bit
      audio_mux_version_a = @audio_mux_version == 1 ? reader.read_bit : 0
      if audio_mux_version_a != 0
        raise Error.new("Unsupported LATM audioMuxVersionA: #{audio_mux_version_a}")
      end

      if @audio_mux_version == 1
        latm_get_value(reader) # taraBufferFullness
      end

      _all_streams_same_time_framing = reader.read_bit
      @num_sub_frames = reader.read_bits(6).to_i + 1
      num_program = reader.read_bits(4).to_i
      num_layer = reader.read_bits(3).to_i

      if num_program > 0 || num_layer > 0
        raise Error.new("Multi-program/multi-layer LATM streams are not supported")
      end

      asc = if @audio_mux_version == 0
              AudioSpecificConfig.parse(reader, check_sync_extension: false)
            else
              asc_len = latm_get_value(reader)
              start_pos = reader.bit_pos
              parsed = AudioSpecificConfig.parse(reader, check_sync_extension: true, max_bits: asc_len)
              consumed = reader.bit_pos - start_pos
              reader.skip_bits(asc_len - consumed) if asc_len > consumed
              parsed
            end

      @frame_length_type = reader.read_bits(3).to_i
      case @frame_length_type
      when 0
        reader.skip_bits(8) # latmBufferFullness
      when 1
        @fixed_frame_length = reader.read_bits(9).to_i
      when 3, 4, 5
        reader.skip_bits(6) # celpFrameLengthTableIndex
      when 6, 7
        reader.skip_bits(1) # hvxcFrameLengthTableIndex
      end

      @other_data_present = reader.read_bit == 1
      @other_data_len_bits = 0
      if @other_data_present
        if @audio_mux_version == 1
          @other_data_len_bits = latm_get_value(reader)
        else
          loop do
            @other_data_len_bits <<= 8
            esc = reader.read_bit
            tmp = reader.read_bits(8).to_i
            @other_data_len_bits += tmp
            break if esc == 0
          end
        end
      end

      crc_check_present = reader.read_bit == 1
      reader.skip_bits(8) if crc_check_present

      @has_config = true
      asc
    end

    private def latm_get_value(reader : BitReader) : Int32
      bytes_for_value = reader.read_bits(2).to_i
      value = 0
      (bytes_for_value + 1).times do
        value = (value << 8) | reader.read_bits(8).to_i
      end
      value
    end

    private def read_next_loas_packet! : Bytes?
      hdr = uninitialized UInt8[3]
      return unless read_exact(hdr.to_slice)

      loop do
        if hdr[0] == 0x56_u8 && (hdr[1] & 0xE0_u8) == 0xE0_u8
          mux_len = (((hdr[1] & 0x1F_u8).to_i) << 8) | hdr[2].to_i
          if mux_len > 0
            @mux_buf = Bytes.new(mux_len, 0_u8) if mux_len > @mux_buf.size
            slice = @mux_buf[0, mux_len]
            return unless read_exact(slice)
            return slice
          end
        end
        hdr[0] = hdr[1]
        hdr[1] = hdr[2]
        nxt = next_byte
        return unless nxt
        hdr[2] = nxt
      end
    end

    private def next_byte : UInt8?
      byte = uninitialized UInt8[1]
      n = @io.read(byte.to_slice)
      n == 1 ? byte[0] : nil
    end

    private def read_exact(dst : Bytes) : Bool
      total = 0
      while total < dst.size
        n = @io.read(dst[total..])
        return false if n == 0
        total += n
      end
      true
    end
  end

  # Decodes an entire LOAS/LATM AAC stream from *io* into interleaved `Float32` PCM.
  def self.decode_latm(io : IO) : Decoded
    decoder = LATMDecoder.new(io)
    channels = decoder.channels
    chunk = Slice(Float32).new(FrameDecoder::SBR_FRAME_SAMPLES * channels, 0_f32)
    collected = Array(Float32).new(FrameDecoder::FRAME_SAMPLES * channels * 16)

    loop do
      frames = decoder.read(chunk)
      break if frames == 0
      collected.concat(chunk[0, frames * channels])
    end

    samples = Slice(Float32).new(collected.size) { |idx| collected.to_unsafe[idx] }
    Decoded.new(samples: samples, sample_rate: decoder.sample_rate, channels: channels)
  end
end
