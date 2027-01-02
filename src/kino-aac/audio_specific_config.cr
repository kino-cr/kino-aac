module Kino::AAC
  # Parsed ISO/IEC 14496-3 `AudioSpecificConfig` (2+ bytes, e.g. from MP4 `esds`).
  struct AudioSpecificConfig
    getter object_type : Int32
    getter sample_rate_index : Int32
    getter sample_rate : Int32
    getter channels : Int32
    getter? frame_length_flag : Bool
    getter? depends_on_core_coder : Bool
    getter? extension_flag : Bool
    getter? sbr_present : Bool
    getter? ps_present : Bool
    getter extension_sample_rate : Int32

    def initialize(
      @object_type : Int32,
      @sample_rate_index : Int32,
      @sample_rate : Int32,
      @channels : Int32,
      @frame_length_flag : Bool = false,
      @depends_on_core_coder : Bool = false,
      @extension_flag : Bool = false,
      @sbr_present : Bool = false,
      @ps_present : Bool = false,
      @extension_sample_rate : Int32 = 0,
    )
    end

    def core_sample_rate : Int32
      @sample_rate
    end

    def output_sample_rate : Int32
      @sbr_present && @extension_sample_rate > 0 ? @extension_sample_rate : @sample_rate
    end

    # Parses an ISO/IEC 14496-3 `AudioSpecificConfig` byte sequence.
    def self.parse(bytes : Bytes) : AudioSpecificConfig
      raise Error.new("AudioSpecificConfig must be at least 2 bytes, got #{bytes.size}") if bytes.size < 2
      parse(BitReader.new(bytes), check_sync_extension: true, max_bits: bytes.size * 8)
    end

    # Parses an ISO/IEC 14496-3 `AudioSpecificConfig` from an active `BitReader`.
    # When `check_sync_extension` is false (e.g. LATM `audioMuxVersion == 0`),
    # parsing stops immediately after `GASpecificConfig` without peeking for `0x2B7`.
    def self.parse(reader : BitReader, *, check_sync_extension : Bool = true, max_bits : Int32? = nil) : AudioSpecificConfig
      start_bit = reader.bit_pos
      limit = max_bits ? Math.min(start_bit + max_bits, reader.bit_pos + reader.bits_remaining) : (reader.bit_pos + reader.bits_remaining)

      object_type = read_object_type(reader)
      sr_idx, sample_rate = read_sample_rate(reader)
      channel_cfg = reader.read_bits(4).to_i
      channels = channel_count_from_config(channel_cfg)

      sbr_present = false
      ps_present = false
      extension_sample_rate = 0

      if object_type == 5 || object_type == 29
        sbr_present = true
        ps_present = (object_type == 29)
        _ext_sr_idx, extension_sample_rate = read_sample_rate(reader)
        object_type = read_object_type(reader)
        if object_type == 22 && (limit - reader.bit_pos) >= 4
          reader.skip_bits(4) # extensionChannelConfiguration
        end
      end

      frame_length_flag = false
      depends_on_core_coder = false
      extension_flag = false

      if (limit - reader.bit_pos) >= 3
        frame_length_flag = reader.read_bit == 1
        depends_on_core_coder = reader.read_bit == 1
        if depends_on_core_coder && (limit - reader.bit_pos) >= 14
          reader.skip_bits(14)
        end
        extension_flag = reader.read_bit == 1 if (limit - reader.bit_pos) >= 1
      end

      # Backward-compatible explicit SBR / PS signaling (syncExtensionType = 0x2B7)
      if check_sync_extension && !sbr_present && (limit - reader.bit_pos) >= 16
        sync_ext = reader.read_bits(11).to_i
        if sync_ext == 0x2B7
          ext_aot = read_object_type(reader)
          if ext_aot == 5 && (limit - reader.bit_pos) >= 1
            sbr_present = reader.read_bit == 1
            if sbr_present && (limit - reader.bit_pos) >= 4
              _ext_sr_idx, extension_sample_rate = read_sample_rate(reader)
              if (limit - reader.bit_pos) >= 12
                sync_ext2 = reader.read_bits(11).to_i
                ps_present = reader.read_bit == 1 if sync_ext2 == 0x548
              end
            end
          elsif ext_aot == 22 && (limit - reader.bit_pos) >= 1
            sbr_present = reader.read_bit == 1
            if sbr_present && (limit - reader.bit_pos) >= 4
              _ext_sr_idx, extension_sample_rate = read_sample_rate(reader)
            end
            reader.skip_bits(4) if (limit - reader.bit_pos) >= 4
          end
        end
      end

      new(
        object_type: object_type,
        sample_rate_index: sr_idx,
        sample_rate: sample_rate,
        channels: channels,
        frame_length_flag: frame_length_flag,
        depends_on_core_coder: depends_on_core_coder,
        extension_flag: extension_flag,
        sbr_present: sbr_present,
        ps_present: ps_present,
        extension_sample_rate: extension_sample_rate,
      )
    end

    private def self.read_object_type(reader : BitReader) : Int32
      obj = reader.read_bits(5).to_i
      obj == 31 ? (32 + reader.read_bits(6).to_i) : obj
    end

    private def self.read_sample_rate(reader : BitReader) : Tuple(Int32, Int32)
      sr_idx = reader.read_bits(4).to_i
      if sr_idx == 15
        rate = reader.read_bits(24).to_i
        raise Error.new("Invalid explicit AAC sample rate: #{rate}") if rate <= 0
        {DecoderTables.sample_rate_index(rate), rate}
      elsif sr_idx < DecoderTables::ALL_SAMPLE_RATES.size
        {sr_idx, DecoderTables::ALL_SAMPLE_RATES[sr_idx]}
      else
        raise Error.new("Invalid AAC sample rate index: #{sr_idx}")
      end
    end

    def self.channel_count_from_config(channel_config : Int32) : Int32
      case channel_config
      when 0..6 then channel_config
      when 7    then 8
      else
        raise Error.new("Unsupported AAC channel configuration: #{channel_config}")
      end
    end
  end
end
