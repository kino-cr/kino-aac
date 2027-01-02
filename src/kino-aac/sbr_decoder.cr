module Kino::AAC
  # Pure-Crystal ISO/IEC 14496-3 Subpart 4 Spectral Band Replication (SBR) decoder
  # for HE-AAC (dual-rate 2x upsampling: 1024 core samples -> 2048 output samples).
  #
  # Implements:
  # - `sbr_extension_data` bitstream parsing (`sbr_header`, `sbr_grid`, `sbr_dtdf`,
  #   `sbr_invf`, `sbr_envelope`, `sbr_noise`, `sbr_sinusoidal_coding`)
  # - ISO frequency band table derivation (`f_master`, `f_tablehigh`, `f_tablelow`, `f_tablenoise`)
  # - 32-band complex QMF analysis filterbank on core AAC PCM
  # - High-frequency patching, chirp whitening, envelope energy adjustment, noise & sinusoidal addition
  # - 64-band complex QMF synthesis filterbank producing 2048 PCM samples at `2 * core_sample_rate`
  class SBRDecoder
    NUM_TIME_SLOTS   = 16
    QMF_SLOTS        = 32
    QMF_HIST         =  8
    QMF_TOTAL_SLOTS  = QMF_SLOTS + QMF_HIST
    LOW_BANDS        =   32
    HIGH_BANDS       =   64
    OUT_SAMPLES      = 2048
    PROTO_LEN        =  640
    MAX_ENVELOPES    =    5
    MAX_NOISE_FLOORS =    2

    FIXFIX = 0
    FIXVAR = 1
    VARFIX = 2
    VARVAR = 3

    # Precomputed near-perfect-reconstruction 640-tap QMF prototype filter and modulation tables.
    private module QMFKernel
      class_getter proto : Slice(Float64) = build_proto
      class_getter ana_cos : Array(Slice(Float64)) = build_ana_cos
      class_getter ana_sin : Array(Slice(Float64)) = build_ana_sin
      class_getter syn_cos : Array(Slice(Float64)) = build_syn_cos
      class_getter syn_sin : Array(Slice(Float64)) = build_syn_sin

      private def self.bessel_i0(x : Float64) : Float64
        sum = 1.0
        term = 1.0
        (1..24).each do |k|
          term *= (x * x) / (4.0 * k * k)
          sum += term
        end
        sum
      end

      private def self.build_proto : Slice(Float64)
        beta = 7.5
        alpha = 1.19
        i0_b = bessel_i0(beta)
        raw = Slice(Float64).new(PROTO_LEN, 0.0)
        h0 = 0.0
        PROTO_LEN.times do |n|
          t = n - (PROTO_LEN - 1) / 2.0
          r = 2.0 * n / (PROTO_LEN - 1) - 1.0
          arg = 1.0 - r * r
          w = bessel_i0(beta * Math.sqrt(arg > 0.0 ? arg : 0.0)) / i0_b
          x = Math::PI * t * alpha / (2.0 * HIGH_BANDS)
          s = x.abs < 1.0e-12 ? 1.0 : Math.sin(x) / x
          val = w * s
          raw[n] = val
          h0 += val
        end

        scale = 128.0 / h0
        Slice(Float64).new(PROTO_LEN) do |n|
          sign = ((n // 128) & 1) == 1 ? -1.0 : 1.0
          raw[n] * scale * sign
        end
      end

      private def self.build_ana_cos : Array(Slice(Float64))
        Array(Slice(Float64)).new(LOW_BANDS) do |k|
          Slice(Float64).new(64) do |m|
            Math.cos(Math::PI / 64.0 * (k + 0.5) * (2 * m - 1))
          end
        end
      end

      private def self.build_ana_sin : Array(Slice(Float64))
        Array(Slice(Float64)).new(LOW_BANDS) do |k|
          Slice(Float64).new(64) do |m|
            Math.sin(Math::PI / 64.0 * (k + 0.5) * (2 * m - 1))
          end
        end
      end

      private def self.build_syn_cos : Array(Slice(Float64))
        Array(Slice(Float64)).new(128) do |n|
          Slice(Float64).new(HIGH_BANDS) do |k|
            Math.cos(Math::PI / 128.0 * (k + 0.5) * (2 * n - 255))
          end
        end
      end

      private def self.build_syn_sin : Array(Slice(Float64))
        Array(Slice(Float64)).new(128) do |n|
          Slice(Float64).new(HIGH_BANDS) do |k|
            Math.sin(Math::PI / 128.0 * (k + 0.5) * (2 * n - 255))
          end
        end
      end
    end

    private class SBRChannelData
      # QMF analysis & synthesis persistent ring buffers
      property ana_buf : Slice(Float64)
      property syn_buf : Slice(Float64)
      # Lowband QMF subband history + current frame: [QMF_TOTAL_SLOTS][LOW_BANDS]
      property x_low_re : Array(Slice(Float64))
      property x_low_im : Array(Slice(Float64))
      # Combined 64-band QMF frame: [QMF_SLOTS][HIGH_BANDS]
      property y_re : Array(Slice(Float64))
      property y_im : Array(Slice(Float64))

      # Grid state
      property bs_frame_class : Int32 = FIXFIX
      property num_env : Int32 = 1
      property num_noise : Int32 = 1
      property t_env : Slice(Int32)
      property t_noise : Slice(Int32)
      property freq_res : Slice(Int32)
      property bs_pointer : Int32 = 0
      property amp_res : Int32 = 1

      # Delta coding flags & inverse filtering modes
      property df_env : Slice(Int32)
      property df_noise : Slice(Int32)
      property invf_mode : Slice(Int32)
      property prev_invf_mode : Slice(Int32)
      property bw_array : Slice(Float64)

      # Decoded integer envelope and noise scalefactors
      property env_sf : Array(Slice(Int32))
      property prev_env_sf : Slice(Int32)
      property prev_freq_res : Int32 = 1
      property noise_sf : Array(Slice(Int32))
      property prev_noise_sf : Slice(Int32)

      # Dequantized envelope & noise energies per [env][band]
      property e_orig : Array(Slice(Float64))
      property q_orig : Array(Slice(Float64))

      # Sinusoidal coding
      property? add_harmonic_flag : Bool = false
      property add_harmonic : Slice(Int32)
      property sine_index : Int32 = 0
      property has_sbr_data : Bool = false

      def initialize
        @ana_buf = Slice(Float64).new(320, 0.0)
        @syn_buf = Slice(Float64).new(1280, 0.0)
        @x_low_re = Array(Slice(Float64)).new(QMF_TOTAL_SLOTS) { Slice(Float64).new(LOW_BANDS, 0.0) }
        @x_low_im = Array(Slice(Float64)).new(QMF_TOTAL_SLOTS) { Slice(Float64).new(LOW_BANDS, 0.0) }
        @y_re = Array(Slice(Float64)).new(QMF_SLOTS) { Slice(Float64).new(HIGH_BANDS, 0.0) }
        @y_im = Array(Slice(Float64)).new(QMF_SLOTS) { Slice(Float64).new(HIGH_BANDS, 0.0) }

        @t_env = Slice(Int32).new(MAX_ENVELOPES + 1, 0)
        @t_env[1] = NUM_TIME_SLOTS
        @t_noise = Slice(Int32).new(MAX_NOISE_FLOORS + 1, 0)
        @t_noise[1] = NUM_TIME_SLOTS
        @freq_res = Slice(Int32).new(MAX_ENVELOPES, 1)

        @df_env = Slice(Int32).new(MAX_ENVELOPES, 0)
        @df_noise = Slice(Int32).new(MAX_NOISE_FLOORS, 0)
        @invf_mode = Slice(Int32).new(5, 0)
        @prev_invf_mode = Slice(Int32).new(5, 0)
        @bw_array = Slice(Float64).new(5, 0.0)

        @env_sf = Array(Slice(Int32)).new(MAX_ENVELOPES) { Slice(Int32).new(64, 0) }
        @prev_env_sf = Slice(Int32).new(64, 0)
        @noise_sf = Array(Slice(Int32)).new(MAX_NOISE_FLOORS) { Slice(Int32).new(5, 0) }
        @prev_noise_sf = Slice(Int32).new(5, 0)

        @e_orig = Array(Slice(Float64)).new(MAX_ENVELOPES) { Slice(Float64).new(64, 0.0) }
        @q_orig = Array(Slice(Float64)).new(MAX_NOISE_FLOORS) { Slice(Float64).new(5, 0.0) }

        @add_harmonic = Slice(Int32).new(64, 0)
      end

      def reset : Nil
        @ana_buf.fill(0.0)
        @syn_buf.fill(0.0)
        @x_low_re.each(&.fill(0.0))
        @x_low_im.each(&.fill(0.0))
        @y_re.each(&.fill(0.0))
        @y_im.each(&.fill(0.0))
        @prev_env_sf.fill(0)
        @prev_noise_sf.fill(0)
        @prev_invf_mode.fill(0)
        @bw_array.fill(0.0)
        @add_harmonic.fill(0)
        @add_harmonic_flag = false
        @has_sbr_data = false
        @sine_index = 0
      end
    end

    getter core_sample_rate : Int32
    getter output_sample_rate : Int32
    getter channels : Int32
    getter? header_received : Bool = false

    # SBR header parameters
    @bs_amp_res : Int32 = 1
    @bs_start_freq : Int32 = 5
    @bs_stop_freq : Int32 = 0
    @bs_xover_band : Int32 = 0
    @bs_freq_scale : Int32 = 2
    @bs_alter_scale : Int32 = 1
    @bs_noise_bands : Int32 = 2
    @bs_limiter_bands : Int32 = 2
    @bs_limiter_gains : Int32 = 2
    @bs_interpol_freq : Int32 = 1
    @bs_smoothing_mode : Int32 = 1

    # Derived frequency band tables
    @f_master : Array(Int32) = [12, 64]
    @f_tablehigh : Array(Int32) = [12, 64]
    @f_tablelow : Array(Int32) = [12, 64]
    @f_tablenoise : Array(Int32) = [12, 64]
    @n_high : Int32 = 1
    @n_low : Int32 = 1
    @n_q : Int32 = 1
    @k_x : Int32 = 32
    @m_bands : Int32 = 0

    # Patch table: array of {target_start, source_start, num_subbands}
    @patches : Array(Tuple(Int32, Int32, Int32)) = [] of Tuple(Int32, Int32, Int32)

    @ch_data : Array(SBRChannelData)
    @w_tmp : Slice(Float64)
    @noise_rng : UInt32 = 0x5A3C9617_u32

    def initialize(@core_sample_rate : Int32, @channels : Int32)
      @output_sample_rate = @core_sample_rate * 2
      @ch_data = Array(SBRChannelData).new(@channels) { SBRChannelData.new }
      @w_tmp = Slice(Float64).new(64, 0.0)
    end

    def reset : Nil
      @ch_data.each(&.reset)
      @noise_rng = 0x5A3C9617_u32
    end

    # Parses an `EXT_SBR_DATA` (`crc_flag = false`) or `EXT_SBR_DATA_CRC` (`crc_flag = true`)
    # payload from `ID_FIL`, associated with the preceding `ID_SCE` (1ch) or `ID_CPE` (2ch)
    # starting at channel index *chan_idx*.
    def parse_extension_data(reader : BitReader, id_aac : Int32, chan_idx : Int32, *, crc_flag : Bool) : Nil
      return if reader.bits_remaining < 2
      if crc_flag
        return if reader.bits_remaining < 10
        reader.skip_bits(10) # bs_sbr_crc_bits
      end

      bs_header_flag = reader.read_bit == 1
      if bs_header_flag
        parse_sbr_header(reader)
      end

      return unless @header_received

      if id_aac == FrameDecoder::ID_SCE
        parse_sbr_single_channel_element(reader, chan_idx)
      elsif id_aac == FrameDecoder::ID_CPE
        parse_sbr_channel_pair_element(reader, chan_idx)
      end
    rescue Error
      # Gracefully ignore truncated or malformed SBR extension payloads so core audio still plays.
    end

    # Runs 32-band QMF analysis, SBR HF generation & envelope adjustment (if SBR data is present),
    # and 64-band QMF synthesis on *core_pcm* (1024 samples), writing 2048 samples to *out_pcm*.
    def process_channel(chan_idx : Int32, core_pcm : Slice(Float64), out_pcm : Slice(Float64)) : Nil
      return if chan_idx >= @channels
      ch = @ch_data[chan_idx]

      # 1. Shift lowband QMF history (keep last QMF_HIST slots)
      QMF_HIST.times do |s|
        ch.x_low_re[s].copy_from(ch.x_low_re[QMF_SLOTS + s])
        ch.x_low_im[s].copy_from(ch.x_low_im[QMF_SLOTS + s])
      end

      # 2. 32-band complex QMF analysis on 1024 core samples -> slots [QMF_HIST .. QMF_HIST + 31]
      qmf_analysis(ch, core_pcm)

      # 3. Prepare 64-band output QMF matrix Y[0..31][0..63]
      # Lowband goes into bands 0...kx (or 0...32 if no SBR header yet)
      kx = (@header_received && ch.has_sbr_data) ? @k_x.clamp(1, LOW_BANDS) : LOW_BANDS
      QMF_SLOTS.times do |slot|
        y_re = ch.y_re[slot].to_unsafe
        y_im = ch.y_im[slot].to_unsafe
        src_re = ch.x_low_re[QMF_HIST + slot].to_unsafe
        src_im = ch.x_low_im[QMF_HIST + slot].to_unsafe

        kx.times do |k|
          y_re[k] = src_re[k]
          y_im[k] = src_im[k]
        end
        k = kx
        while k < HIGH_BANDS
          y_re[k] = 0.0
          y_im[k] = 0.0
          k += 1
        end
      end

      # 4. HF generation + envelope adjustment if SBR data was received for this channel
      if @header_received && ch.has_sbr_data && @m_bands > 0 && !@patches.empty?
        generate_and_adjust_hf(ch)
      end

      # 5. 64-band complex QMF synthesis -> 2048 output PCM samples
      qmf_synthesis(ch, out_pcm)
    end

    # -------------------------------------------------------------------------
    # SBR Bitstream Parsing
    # -------------------------------------------------------------------------

    private def parse_sbr_header(reader : BitReader) : Nil
      return if reader.bits_remaining < 16

      amp_res = reader.read_bit
      start_freq = reader.read_bits(4).to_i
      stop_freq = reader.read_bits(4).to_i
      xover_band = reader.read_bits(3).to_i
      reader.skip_bits(2) # bs_reserved
      extra_1 = reader.read_bit == 1
      extra_2 = reader.read_bit == 1

      freq_scale = 2
      alter_scale = 1
      noise_bands = 2
      if extra_1 && reader.bits_remaining >= 5
        freq_scale = reader.read_bits(2).to_i
        alter_scale = reader.read_bit
        noise_bands = reader.read_bits(2).to_i
      end

      limiter_bands = 2
      limiter_gains = 2
      interpol_freq = 1
      smoothing_mode = 1
      if extra_2 && reader.bits_remaining >= 6
        limiter_bands = reader.read_bits(2).to_i
        limiter_gains = reader.read_bits(2).to_i
        interpol_freq = reader.read_bit
        smoothing_mode = reader.read_bit
      end

      changed = !@header_received ||
                start_freq != @bs_start_freq ||
                stop_freq != @bs_stop_freq ||
                xover_band != @bs_xover_band ||
                freq_scale != @bs_freq_scale ||
                alter_scale != @bs_alter_scale ||
                noise_bands != @bs_noise_bands

      @bs_amp_res = amp_res
      @bs_start_freq = start_freq
      @bs_stop_freq = stop_freq
      @bs_xover_band = xover_band
      @bs_freq_scale = freq_scale
      @bs_alter_scale = alter_scale
      @bs_noise_bands = noise_bands
      @bs_limiter_bands = limiter_bands
      @bs_limiter_gains = limiter_gains
      @bs_interpol_freq = interpol_freq
      @bs_smoothing_mode = smoothing_mode
      @header_received = true

      derive_frequency_tables if changed
    end

    private def parse_sbr_single_channel_element(reader : BitReader, chan_idx : Int32) : Nil
      return if chan_idx >= @channels
      ch = @ch_data[chan_idx]

      if reader.read_bit == 1 # bs_data_extra
        reader.skip_bits(4)
      end

      parse_sbr_grid(reader, ch)
      parse_sbr_dtdf(reader, ch)
      parse_sbr_invf(reader, ch)
      parse_sbr_envelope(reader, ch, coupling: false, ch_idx: 0)
      parse_sbr_noise(reader, ch, coupling: false, ch_idx: 0)

      ch.add_harmonic_flag = reader.read_bit == 1
      if ch.add_harmonic_flag?
        @n_high.times { |i| ch.add_harmonic[i] = reader.read_bit }
      else
        ch.add_harmonic.fill(0)
      end

      skip_sbr_extended_data(reader)
      dequantize_single(ch)
      ch.has_sbr_data = true
    end

    private def parse_sbr_channel_pair_element(reader : BitReader, chan_idx : Int32) : Nil
      return if chan_idx + 1 >= @channels
      ch0 = @ch_data[chan_idx]
      ch1 = @ch_data[chan_idx + 1]

      if reader.read_bit == 1 # bs_data_extra
        reader.skip_bits(8)
      end

      coupling = reader.read_bit == 1
      if coupling
        parse_sbr_grid(reader, ch0)
        copy_grid(ch0, ch1)
        parse_sbr_dtdf(reader, ch0)
        parse_sbr_dtdf(reader, ch1)
        parse_sbr_invf(reader, ch0)
        @n_q.times { |i| ch1.invf_mode[i] = ch0.invf_mode[i] }
        parse_sbr_envelope(reader, ch0, coupling: true, ch_idx: 0)
        parse_sbr_noise(reader, ch0, coupling: true, ch_idx: 0)
        parse_sbr_envelope(reader, ch1, coupling: true, ch_idx: 1)
        parse_sbr_noise(reader, ch1, coupling: true, ch_idx: 1)
      else
        parse_sbr_grid(reader, ch0)
        parse_sbr_grid(reader, ch1)
        parse_sbr_dtdf(reader, ch0)
        parse_sbr_dtdf(reader, ch1)
        parse_sbr_invf(reader, ch0)
        parse_sbr_invf(reader, ch1)
        parse_sbr_envelope(reader, ch0, coupling: false, ch_idx: 0)
        parse_sbr_envelope(reader, ch1, coupling: false, ch_idx: 1)
        parse_sbr_noise(reader, ch0, coupling: false, ch_idx: 0)
        parse_sbr_noise(reader, ch1, coupling: false, ch_idx: 1)
      end

      ch0.add_harmonic_flag = reader.read_bit == 1
      if ch0.add_harmonic_flag?
        @n_high.times { |i| ch0.add_harmonic[i] = reader.read_bit }
      else
        ch0.add_harmonic.fill(0)
      end

      ch1.add_harmonic_flag = reader.read_bit == 1
      if ch1.add_harmonic_flag?
        @n_high.times { |i| ch1.add_harmonic[i] = reader.read_bit }
      else
        ch1.add_harmonic.fill(0)
      end

      skip_sbr_extended_data(reader)

      if coupling
        dequantize_coupled(ch0, ch1)
      else
        dequantize_single(ch0)
        dequantize_single(ch1)
      end
      ch0.has_sbr_data = true
      ch1.has_sbr_data = true
    end

    private def copy_grid(src : SBRChannelData, dst : SBRChannelData) : Nil
      dst.bs_frame_class = src.bs_frame_class
      dst.num_env = src.num_env
      dst.num_noise = src.num_noise
      dst.bs_pointer = src.bs_pointer
      dst.amp_res = src.amp_res
      dst.t_env.copy_from(src.t_env)
      dst.t_noise.copy_from(src.t_noise)
      dst.freq_res.copy_from(src.freq_res)
    end

    private def parse_sbr_grid(reader : BitReader, ch : SBRChannelData) : Nil
      frame_class = reader.read_bits(2).to_i
      ch.bs_frame_class = frame_class

      case frame_class
      when FIXFIX
        tmp = reader.read_bits(2).to_i
        num_env = 1 << tmp
        num_env = MAX_ENVELOPES if num_env > MAX_ENVELOPES
        res = reader.read_bit
        ch.num_env = num_env
        ch.bs_pointer = 0
        num_env.times { |i| ch.freq_res[i] = res }

        # Uniform time borders over [0..NUM_TIME_SLOTS]
        ch.t_env[0] = 0
        (1...num_env).each do |i|
          ch.t_env[i] = (NUM_TIME_SLOTS * i) // num_env
        end
        ch.t_env[num_env] = NUM_TIME_SLOTS
      when FIXVAR
        abs_trail = reader.read_bits(2).to_i + NUM_TIME_SLOTS
        n_rel = reader.read_bits(2).to_i
        num_env = n_rel + 1
        ch.num_env = num_env

        rel_trail = StaticArray(Int32, 4).new(0)
        n_rel.times { |i| rel_trail[i] = 2 * reader.read_bits(2).to_i + 2 }

        ptr_bits = ceil_log2(num_env + 1)
        ch.bs_pointer = reader.read_bits(ptr_bits).to_i
        num_env.times { |i| ch.freq_res[num_env - 1 - i] = reader.read_bit }

        ch.t_env[0] = 0
        ch.t_env[num_env] = abs_trail
        pos = abs_trail
        (num_env - 1).downto(1) do |i|
          pos -= rel_trail[num_env - 1 - i]
          ch.t_env[i] = pos.clamp(0, NUM_TIME_SLOTS)
        end
      when VARFIX
        abs_lead = reader.read_bits(2).to_i
        n_rel = reader.read_bits(2).to_i
        num_env = n_rel + 1
        ch.num_env = num_env

        rel_lead = StaticArray(Int32, 4).new(0)
        n_rel.times { |i| rel_lead[i] = 2 * reader.read_bits(2).to_i + 2 }

        ptr_bits = ceil_log2(num_env + 1)
        ch.bs_pointer = reader.read_bits(ptr_bits).to_i
        num_env.times { |i| ch.freq_res[i] = reader.read_bit }

        ch.t_env[0] = abs_lead
        pos = abs_lead
        (1...num_env).each do |i|
          pos += rel_lead[i - 1]
          ch.t_env[i] = pos.clamp(0, NUM_TIME_SLOTS)
        end
        ch.t_env[num_env] = NUM_TIME_SLOTS
      else # VARVAR
        abs_lead = reader.read_bits(2).to_i
        abs_trail = reader.read_bits(2).to_i + NUM_TIME_SLOTS
        n_rel_lead = reader.read_bits(2).to_i
        n_rel_trail = reader.read_bits(2).to_i
        num_env = n_rel_lead + n_rel_trail + 1
        num_env = MAX_ENVELOPES if num_env > MAX_ENVELOPES
        ch.num_env = num_env

        rel_lead = StaticArray(Int32, 4).new(0)
        rel_trail = StaticArray(Int32, 4).new(0)
        n_rel_lead.times { |i| rel_lead[i] = 2 * reader.read_bits(2).to_i + 2 }
        n_rel_trail.times { |i| rel_trail[i] = 2 * reader.read_bits(2).to_i + 2 }

        ptr_bits = ceil_log2(num_env + 1)
        ch.bs_pointer = reader.read_bits(ptr_bits).to_i
        num_env.times { |i| ch.freq_res[i] = reader.read_bit }

        ch.t_env[0] = abs_lead
        pos = abs_lead
        n_rel_lead.times do |i|
          pos += rel_lead[i]
          ch.t_env[i + 1] = pos.clamp(0, NUM_TIME_SLOTS) if i + 1 < num_env
        end
        ch.t_env[num_env] = abs_trail
        pos = abs_trail
        n_rel_trail.times do |i|
          pos -= rel_trail[i]
          idx = num_env - 1 - i
          ch.t_env[idx] = pos.clamp(0, NUM_TIME_SLOTS) if idx > 0
        end
      end

      # Noise floor time grid
      ch.num_noise = ch.num_env > 1 ? 2 : 1
      ch.t_noise[0] = ch.t_env[0]
      if ch.num_noise == 1
        ch.t_noise[1] = ch.t_env[ch.num_env]
      else
        middle = middle_border(ch)
        ch.t_noise[1] = ch.t_env[middle.clamp(1, ch.num_env - 1)]
        ch.t_noise[2] = ch.t_env[ch.num_env]
      end

      # ISO 14496-3 4.6.18.3.5: FIXFIX with 1 envelope always uses 1.5 dB resolution
      ch.amp_res = (frame_class == FIXFIX && ch.num_env == 1) ? 0 : @bs_amp_res
    end

    private def middle_border(ch : SBRChannelData) : Int32
      case ch.bs_frame_class
      when FIXFIX
        ch.num_env // 2
      when VARFIX
        case ch.bs_pointer
        when 0 then 1
        when 1 then ch.num_env - 1
        else        ch.bs_pointer - 1
        end
      else # FIXVAR, VARVAR
        ch.bs_pointer > 1 ? (ch.num_env + 1 - ch.bs_pointer) : (ch.num_env - 1)
      end
    end

    private def ceil_log2(val : Int32) : Int32
      bits = 0
      n = 1
      while n < val
        n <<= 1
        bits += 1
      end
      bits
    end

    private def parse_sbr_dtdf(reader : BitReader, ch : SBRChannelData) : Nil
      ch.num_env.times { |i| ch.df_env[i] = reader.read_bit }
      ch.num_noise.times { |i| ch.df_noise[i] = reader.read_bit }
    end

    private def parse_sbr_invf(reader : BitReader, ch : SBRChannelData) : Nil
      @n_q.times { |i| ch.invf_mode[i] = reader.read_bits(2).to_i }
    end

    private def parse_sbr_envelope(reader : BitReader, ch : SBRChannelData, *, coupling : Bool, ch_idx : Int32) : Nil
      if coupling && ch_idx == 1
        shift = 1
        if ch.amp_res == 1
          bits = 5
          t_huff = SBRTables::T_HUFF_ENV_BAL_3_0
          f_huff = SBRTables::F_HUFF_ENV_BAL_3_0
          offset = 12
        else
          bits = 6
          t_huff = SBRTables::T_HUFF_ENV_BAL_1_5
          f_huff = SBRTables::F_HUFF_ENV_BAL_1_5
          offset = 24
        end
      else
        shift = 0
        if ch.amp_res == 1
          bits = 6
          t_huff = SBRTables::T_HUFF_ENV_3_0
          f_huff = SBRTables::F_HUFF_ENV_3_0
          offset = 31
        else
          bits = 7
          t_huff = SBRTables::T_HUFF_ENV_1_5
          f_huff = SBRTables::F_HUFF_ENV_1_5
          offset = 60
        end
      end

      ch.num_env.times do |l|
        res = ch.freq_res[l]
        n_band = res == 1 ? @n_high : @n_low
        row = ch.env_sf[l]

        if ch.df_env[l] == 0
          val = reader.read_bits(bits).to_i << shift
          row[0] = val
          (1...n_band).each do |k|
            val += (f_huff.decode(reader) - offset) << shift
            row[k] = val
          end
        else
          prev_row = l == 0 ? ch.prev_env_sf : ch.env_sf[l - 1]
          prev_res = l == 0 ? ch.prev_freq_res : ch.freq_res[l - 1]
          n_band.times do |k|
            prev_val = map_prev_env(prev_row, prev_res, res, k)
            row[k] = prev_val + ((t_huff.decode(reader) - offset) << shift)
          end
        end
      end

      if ch.num_env > 0
        last = ch.num_env - 1
        ch.prev_env_sf.copy_from(ch.env_sf[last])
        ch.prev_freq_res = ch.freq_res[last]
      end
    end

    private def map_prev_env(prev_row : Slice(Int32), prev_res : Int32, curr_res : Int32, k : Int32) : Int32
      return prev_row[k] if prev_res == curr_res
      if curr_res == 1 # prev was low, curr is high
        target = @f_tablehigh[k]
        idx = 0
        while idx + 1 < @n_low && @f_tablelow[idx + 1] <= target
          idx += 1
        end
        prev_row[idx]
      else # prev was high, curr is low
        target = @f_tablelow[k]
        idx = 0
        while idx + 1 < @n_high && @f_tablehigh[idx + 1] <= target
          idx += 1
        end
        prev_row[idx]
      end
    end

    private def parse_sbr_noise(reader : BitReader, ch : SBRChannelData, *, coupling : Bool, ch_idx : Int32) : Nil
      if coupling && ch_idx == 1
        shift = 1
        t_huff = SBRTables::T_HUFF_NOISE_BAL_3_0
        f_huff = SBRTables::F_HUFF_ENV_BAL_3_0
        offset = 12
      else
        shift = 0
        t_huff = SBRTables::T_HUFF_NOISE_3_0
        f_huff = SBRTables::F_HUFF_ENV_3_0
        offset = 31
      end

      ch.num_noise.times do |l|
        row = ch.noise_sf[l]
        if ch.df_noise[l] == 0
          val = reader.read_bits(5).to_i << shift
          row[0] = val
          (1...@n_q).each do |k|
            val += (f_huff.decode(reader) - offset) << shift
            row[k] = val
          end
        else
          prev_row = l == 0 ? ch.prev_noise_sf : ch.noise_sf[l - 1]
          @n_q.times do |k|
            row[k] = prev_row[k] + ((t_huff.decode(reader) - offset) << shift)
          end
        end
      end

      if ch.num_noise > 0
        ch.prev_noise_sf.copy_from(ch.noise_sf[ch.num_noise - 1])
      end
    end

    private def skip_sbr_extended_data(reader : BitReader) : Nil
      return if reader.bits_remaining < 1
      return unless reader.read_bit == 1 # bs_extended_data
      return if reader.bits_remaining < 4
      cnt = reader.read_bits(4).to_i
      if cnt == 15 && reader.bits_remaining >= 8
        cnt += reader.read_bits(8).to_i
      end
      bits = cnt * 8
      reader.skip_bits(bits) if bits > 0 && reader.bits_remaining >= bits
    end

    # -------------------------------------------------------------------------
    # Envelope & Noise Dequantization (ISO/IEC 14496-3 4.6.18.3.5)
    # -------------------------------------------------------------------------

    # Reference offset converting ISO 16-bit QMF energy units to normalized [-1, 1] QMF units.
    ENV_REF_OFFSET = 24.0

    private def dequantize_single(ch : SBRChannelData) : Nil
      alpha = ch.amp_res == 1 ? 1.0 : 0.5
      ch.num_env.times do |l|
        n_band = ch.freq_res[l] == 1 ? @n_high : @n_low
        n_band.times do |k|
          exp = (ch.env_sf[l][k] * alpha - ENV_REF_OFFSET).clamp(-60.0, 20.0)
          ch.e_orig[l][k] = 2.0 ** exp
        end
      end
      ch.num_noise.times do |l|
        @n_q.times do |k|
          exp = (6.0 - ch.noise_sf[l][k]).clamp(-30.0, 20.0)
          ch.q_orig[l][k] = 2.0 ** exp
        end
      end
    end

    private def dequantize_coupled(ch0 : SBRChannelData, ch1 : SBRChannelData) : Nil
      alpha = ch0.amp_res == 1 ? 1.0 : 0.5
      pan_offset = ch0.amp_res == 1 ? 12.0 : 24.0

      ch0.num_env.times do |l|
        n_band = ch0.freq_res[l] == 1 ? @n_high : @n_low
        n_band.times do |k|
          e_exp = (ch0.env_sf[l][k] * alpha - ENV_REF_OFFSET + 1.0).clamp(-60.0, 20.0)
          e_total = 2.0 ** e_exp
          bal_exp = ((ch1.env_sf[l][k] - pan_offset) * alpha).clamp(-30.0, 30.0)
          ratio = 2.0 ** bal_exp
          ch0.e_orig[l][k] = e_total / (1.0 + ratio)
          ch1.e_orig[l][k] = e_total * ratio / (1.0 + ratio)
        end
      end

      ch0.num_noise.times do |l|
        @n_q.times do |k|
          q_exp = (7.0 - ch0.noise_sf[l][k]).clamp(-30.0, 20.0)
          q_total = 2.0 ** q_exp
          bal_exp = (ch1.noise_sf[l][k] - 12.0).clamp(-30.0, 30.0)
          ratio = 2.0 ** bal_exp
          ch0.q_orig[l][k] = q_total / (1.0 + ratio)
          ch1.q_orig[l][k] = q_total * ratio / (1.0 + ratio)
        end
      end
    end

    # -------------------------------------------------------------------------
    # Frequency Band Tables & Patch Construction (ISO/IEC 14496-3 4.6.18.3.2)
    # -------------------------------------------------------------------------

    private def derive_frequency_tables : Nil
      fs = @output_sample_rate
      start_min = if fs < 32_000
                    ((3000.0 * 128.0) / fs).round.to_i
                  elsif fs < 64_000
                    ((4000.0 * 128.0) / fs).round.to_i
                  else
                    ((5000.0 * 128.0) / fs).round.to_i
                  end

      offset_idx = if fs <= 16_000
                     0
                   elsif fs <= 22_050
                     1
                   elsif fs <= 24_000
                     2
                   elsif fs <= 32_000
                     3
                   elsif fs <= 64_000
                     4
                   else
                     5
                   end

      k0 = (start_min + SBRTables::SBR_OFFSET[offset_idx][@bs_start_freq]).clamp(1, 32)

      stop_min = if fs < 32_000
                   ((6000.0 * 128.0) / fs).round.to_i
                 elsif fs < 64_000
                   ((8000.0 * 128.0) / fs).round.to_i
                 else
                   ((10000.0 * 128.0) / fs).round.to_i
                 end

      k2 = case @bs_stop_freq
           when 14
             Math.min(2 * k0, 64)
           when 15
             Math.min(3 * k0, 64)
           when 0
             stop_min
           else
             stop_dk = Array(Int32).new(13) do |i|
               a = (stop_min * ((64.0 / stop_min) ** ((i + 1) / 13.0))).round.to_i
               b = (stop_min * ((64.0 / stop_min) ** (i / 13.0))).round.to_i
               a - b
             end
             stop_dk.sort!
             sum_dk = 0
             @bs_stop_freq.times { |i| sum_dk += stop_dk[i] }
             Math.min(64, stop_min + sum_dk)
           end
      k2 = k2.clamp(k0 + 1, 64)

      @f_master = build_f_master(k0, k2)
      xover = @bs_xover_band.clamp(0, Math.max(0, @f_master.size - 2))
      @f_tablehigh = @f_master[xover..]
      @n_high = Math.max(1, @f_tablehigh.size - 1)
      @k_x = @f_tablehigh[0].clamp(1, LOW_BANDS)
      @m_bands = (@f_tablehigh[@n_high] - @k_x).clamp(0, HIGH_BANDS - @k_x)

      @n_low = (@n_high // 2) + (@n_high & 1)
      @f_tablelow = Array(Int32).new(@n_low + 1, 0)
      @f_tablelow[0] = @f_tablehigh[0]
      (1..@n_low).each do |i|
        @f_tablelow[i] = @f_tablehigh[2 * i - (@n_high & 1)]
      end

      if @bs_noise_bands == 0
        @n_q = 1
        @f_tablenoise = [@k_x, @k_x + @m_bands]
      else
        ratio = k2.to_f64 / @k_x.to_f64
        @n_q = Math.max(1, (@bs_noise_bands * Math.log2(ratio)).round.to_i).clamp(1, 5)
        @f_tablenoise = Array(Int32).new(@n_q + 1, 0)
        @f_tablenoise[0] = @f_tablelow[0]
        idx = 0
        (1..@n_q).each do |k|
          idx += (@n_low - idx) // (@n_q + 1 - k)
          @f_tablenoise[k] = @f_tablelow[idx]
        end
      end

      build_patches(k0)
    end

    private def build_f_master(k0 : Int32, k2 : Int32) : Array(Int32)
      if @bs_freq_scale == 0
        dk = @bs_alter_scale == 0 ? 1 : 2
        num_bands = @bs_alter_scale == 0 ? (2 * ((k2 - k0) // 2)) : (2 * ((k2 - k0 + 2) // 4))
        num_bands = Math.max(1, num_bands)
        k2_ach = k0 + num_bands * dk
        k2_diff = k2 - k2_ach
        v_dk = Array(Int32).new(num_bands, dk)
        if k2_diff != 0
          incr = k2_diff > 0 ? -1 : 1
          k = k2_diff > 0 ? (num_bands - 1) : 0
          diff = k2_diff.abs
          while diff > 0
            v_dk[k] -= incr
            k += incr
            k = k.clamp(0, num_bands - 1)
            diff -= 1
          end
        end
        master = Array(Int32).new(num_bands + 1, k0)
        num_bands.times { |i| master[i + 1] = master[i] + v_dk[i] }
        return master
      end

      bands = case @bs_freq_scale
              when 1 then 12
              when 2 then 10
              else        8
              end
      warp = @bs_alter_scale == 0 ? 1.0 : 1.3
      two_regions = (k2.to_f64 / k0.to_f64) > 2.2449
      k1 = two_regions ? (2 * k0) : k2

      num_bands_0 = 2 * ((bands * Math.log(k1.to_f64 / k0.to_f64) / (2.0 * Math.log(2.0))).round.to_i)
      num_bands_0 = Math.max(2, num_bands_0)
      v_dk0 = Array(Int32).new(num_bands_0) do |i|
        a = (k0 * ((k1.to_f64 / k0.to_f64) ** ((i + 1).to_f64 / num_bands_0))).round.to_i
        b = (k0 * ((k1.to_f64 / k0.to_f64) ** (i.to_f64 / num_bands_0))).round.to_i
        Math.max(1, a - b)
      end
      v_dk0.sort!

      master = Array(Int32).new(num_bands_0 + 1, k0)
      num_bands_0.times { |i| master[i + 1] = master[i] + v_dk0[i] }

      if two_regions && k2 > k1
        num_bands_1 = 2 * ((bands * Math.log(k2.to_f64 / k1.to_f64) / (2.0 * Math.log(2.0) * warp)).round.to_i)
        if num_bands_1 > 0
          v_dk1 = Array(Int32).new(num_bands_1) do |i|
            a = (k1 * ((k2.to_f64 / k1.to_f64) ** ((i + 1).to_f64 / num_bands_1))).round.to_i
            b = (k1 * ((k2.to_f64 / k1.to_f64) ** (i.to_f64 / num_bands_1))).round.to_i
            Math.max(1, a - b)
          end
          v_dk1.sort!
          if v_dk1[0] < v_dk0.last
            change = Math.min(v_dk0.last - v_dk1[0], (v_dk1.last - v_dk1[0]) // 2)
            v_dk1[0] += change
            v_dk1[v_dk1.size - 1] -= change
            v_dk1.sort!
          end
          cur = master.last
          v_dk1.each do |d|
            cur += d
            master << cur
          end
        end
      end

      master
    end

    private def build_patches(k0 : Int32) : Nil
      @patches.clear
      return if @m_bands <= 0 || k0 <= 1

      msb = k0
      usb = @k_x
      goal_sb = ((2.048e6 / @output_sample_rate).round.to_i).clamp(k0 + 1, 64)

      # Find highest f_master entry <= goal_sb
      k_idx = 0
      while k_idx + 1 < @f_master.size && @f_master[k_idx + 1] <= goal_sb
        k_idx += 1
      end

      loop do
        j = k_idx
        odd = 0
        sb = 0
        loop do
          sb = @f_master[j] - usb
          odd = (@f_master[j] - 2 + k0) & 1
          break if sb <= k0 - 1 - odd || j <= 0
          j -= 1
        end
        if sb <= 0
          # Fallback: copy remaining subbands from lowband starting at 1
          rem = (@k_x + @m_bands) - usb
          break if rem <= 0
          src_max = Math.max(1, @k_x - 1)
          take = Math.min(rem, src_max)
          @patches << {usb, 1, take}
          usb += take
          break if usb >= @k_x + @m_bands || @patches.size >= 6
          next
        end

        src_start = (k0 - odd - sb).clamp(1, Math.max(1, @k_x - 1))
        take = Math.min(sb, (@k_x + @m_bands) - usb)
        take = Math.min(take, LOW_BANDS - src_start)
        break if take <= 0
        @patches << {usb, src_start, take}
        usb += take
        msb = @f_master[j]
        break if usb >= @k_x + @m_bands || @patches.size >= 6
      end
    end

    # -------------------------------------------------------------------------
    # HF Generation (Patching) & Envelope Adjustment
    # -------------------------------------------------------------------------

    private def generate_and_adjust_hf(ch : SBRChannelData) : Nil
      # Update smoothed chirp factors per noise band
      @n_q.times do |b|
        target_bw = case ch.invf_mode[b]
                    when 0 then 0.0
                    when 1 then 0.6
                    when 2 then 0.75
                    else        0.9
                    end
        ch.bw_array[b] = target_bw < ch.bw_array[b] ? (0.75 * target_bw + 0.25 * ch.bw_array[b]) : (0.90625 * target_bw + 0.09375 * ch.bw_array[b])
        ch.bw_array[b] = 0.0 if ch.bw_array[b] < 0.015625
      end

      # 1. Patch lowband QMF subbands into highband Y[0..31][kx..kx+M-1]
      @patches.each do |target_start, src_start, count|
        count.times do |i|
          dst_k = target_start + i
          src_k = src_start + i
          next if dst_k >= HIGH_BANDS || src_k >= LOW_BANDS

          # Find chirp factor for this subband
          bw = chirp_for_band(ch, dst_k)
          bw2 = bw * bw

          # Simple 2nd-order inverse filtering / whitening when bw > 0
          a0_re = 0.0
          a0_im = 0.0
          if bw > 0.0
            # Compute lag-1 autocorrelation over slots [QMF_HIST-2 .. QMF_HIST+31]
            r0 = 0.0
            r1_re = 0.0
            r1_im = 0.0
            (2...QMF_TOTAL_SLOTS).each do |s|
              c_re = ch.x_low_re[s][src_k]
              c_im = ch.x_low_im[s][src_k]
              p_re = ch.x_low_re[s - 1][src_k]
              p_im = ch.x_low_im[s - 1][src_k]
              r0 += p_re * p_re + p_im * p_im
              r1_re += c_re * p_re + c_im * p_im
              r1_im += c_im * p_re - c_re * p_im
            end
            if r0 > 1.0e-12
              a0_re = (-r1_re / r0).clamp(-0.99, 0.99) * bw
              a0_im = (-r1_im / r0).clamp(-0.99, 0.99) * bw
            end
          end

          QMF_SLOTS.times do |slot|
            s = QMF_HIST + slot
            x0_re = ch.x_low_re[s][src_k]
            x0_im = ch.x_low_im[s][src_k]
            if bw > 0.0
              x1_re = ch.x_low_re[s - 1][src_k]
              x1_im = ch.x_low_im[s - 1][src_k]
              ch.y_re[slot][dst_k] = x0_re + (a0_re * x1_re - a0_im * x1_im) * (1.0 - 0.25 * bw2)
              ch.y_im[slot][dst_k] = x0_im + (a0_re * x1_im + a0_im * x1_re) * (1.0 - 0.25 * bw2)
            else
              ch.y_re[slot][dst_k] = x0_re
              ch.y_im[slot][dst_k] = x0_im
            end
          end
        end
      end

      # 2. Envelope energy adjustment + noise floor + sinusoidal addition
      ch.num_env.times do |l|
        t_start = (ch.t_env[l] * 2).clamp(0, QMF_SLOTS)
        t_end = (ch.t_env[l + 1] * 2).clamp(t_start, QMF_SLOTS)
        next if t_end <= t_start

        # Find active noise floor index for this envelope
        noise_idx = 0
        if ch.num_noise > 1 && ch.t_env[l] >= ch.t_noise[1]
          noise_idx = 1
        end

        res = ch.freq_res[l]
        ftable = res == 1 ? @f_tablehigh : @f_tablelow
        n_band = res == 1 ? @n_high : @n_low
        dt = (t_end - t_start).to_f64

        n_band.times do |m|
          k_start = ftable[m].clamp(@k_x, HIGH_BANDS)
          k_end = ftable[m + 1].clamp(k_start, HIGH_BANDS)
          next if k_end <= k_start

          e_orig = ch.e_orig[l][m]
          q_band = noise_band_for_subband(k_start)
          q_orig = ch.q_orig[noise_idx][q_band]

          # Check if a sinusoid is signaled in this band
          sine_subband = -1
          if ch.add_harmonic_flag?
            if res == 1
              sine_subband = (k_start + k_end) // 2 if ch.add_harmonic[m] == 1
            else
              # Check any high-res band inside [k_start, k_end)
              @n_high.times do |hi|
                if @f_tablehigh[hi] >= k_start && @f_tablehigh[hi + 1] <= k_end && ch.add_harmonic[hi] == 1
                  sine_subband = (@f_tablehigh[hi] + @f_tablehigh[hi + 1]) // 2
                  break
                end
              end
            end
          end

          # Measure current HF patch energy across [t_start...t_end) x [k_start...k_end)
          e_curr = 0.0
          (t_start...t_end).each do |slot|
            y_re = ch.y_re[slot].to_unsafe
            y_im = ch.y_im[slot].to_unsafe
            (k_start...k_end).each do |k|
              e_curr += y_re[k] * y_re[k] + y_im[k] * y_im[k]
            end
          end
          e_curr /= (dt * (k_end - k_start))

          denom = 1.0 + q_orig
          if sine_subband >= 0
            # Split energy between tonal sinusoid and background HF
            s_m = Math.sqrt(e_orig / denom)
            q_m = Math.sqrt(e_orig * q_orig / denom) * 0.5
            g_lim = e_curr > 1.0e-12 ? Math.sqrt((e_orig * 0.15) / (denom * e_curr)) : 0.0
          else
            s_m = 0.0
            q_m = Math.sqrt(e_orig * q_orig / denom)
            g_lim = e_curr > 1.0e-12 ? Math.sqrt(e_orig / (denom * e_curr)) : 0.0
          end
          # Gain limiter (prevents extreme amplification of near-zero core HF)
          g_lim = 100.0 if g_lim > 100.0

          (t_start...t_end).each do |slot|
            y_re = ch.y_re[slot].to_unsafe
            y_im = ch.y_im[slot].to_unsafe
            phi_idx = (ch.sine_index + slot) & 3
            (k_start...k_end).each do |k|
              n_re = next_noise * q_m
              n_im = next_noise * q_m
              val_re = y_re[k] * g_lim + n_re
              val_im = y_im[k] * g_lim + n_im
              if k == sine_subband && s_m > 0.0
                # Center-of-subband complex sinusoid at pi/2 rad/slot
                psi = (k & 1) == 1 ? -1.0 : 1.0
                case phi_idx
                when 0 then val_re += s_m
                when 1 then val_im += s_m * psi
                when 2 then val_re -= s_m
                else        val_im -= s_m * psi
                end
              end
              y_re[k] = val_re
              y_im[k] = val_im
            end
          end
        end
      end

      ch.sine_index = (ch.sine_index + QMF_SLOTS) & 3
    end

    private def chirp_for_band(ch : SBRChannelData, subband : Int32) : Float64
      ch.bw_array[noise_band_for_subband(subband)]
    end

    private def noise_band_for_subband(subband : Int32) : Int32
      @n_q.times do |q|
        return q if subband < @f_tablenoise[q + 1]
      end
      Math.max(0, @n_q - 1)
    end

    @[AlwaysInline]
    private def next_noise : Float64
      @noise_rng = @noise_rng &* 1_664_525_u32 &+ 1_013_904_223_u32
      # Approximate zero-mean unit-variance complex noise component (std = 1/sqrt(2))
      ((@noise_rng.to_i32!).to_f64 / 2_147_483_648.0) * 1.22474487139
    end

    # -------------------------------------------------------------------------
    # 32-band Complex QMF Analysis & 64-band Complex QMF Synthesis
    # -------------------------------------------------------------------------

    private def qmf_analysis(ch : SBRChannelData, core_pcm : Slice(Float64)) : Nil
      v = ch.ana_buf.to_unsafe
      proto = QMFKernel.proto.to_unsafe
      w = @w_tmp.to_unsafe
      ana_cos = QMFKernel.ana_cos
      ana_sin = QMFKernel.ana_sin
      src = core_pcm.to_unsafe

      QMF_SLOTS.times do |slot|
        # Shift delay line right by 32 samples
        (319).downto(32) do |i|
          v[i] = v[i - 32]
        end
        base = slot * 32
        32.times do |n|
          v[31 - n] = src[base + n]
        end

        # Window & polyphase fold into 64 samples
        64.times do |m|
          acc = 0.0
          5.times do |j|
            idx = j * 64 + m
            acc += v[idx] * proto[idx * 2]
          end
          w[m] = acc
        end

        # 32-band complex modulation
        out_re = ch.x_low_re[QMF_HIST + slot].to_unsafe
        out_im = ch.x_low_im[QMF_HIST + slot].to_unsafe
        LOW_BANDS.times do |k|
          c_row = ana_cos[k].to_unsafe
          s_row = ana_sin[k].to_unsafe
          re = 0.0
          im = 0.0
          64.times do |m|
            wm = w[m]
            re += wm * c_row[m]
            im += wm * s_row[m]
          end
          out_re[k] = re
          out_im[k] = im
        end
      end
    end

    private def qmf_synthesis(ch : SBRChannelData, out_pcm : Slice(Float64)) : Nil
      v = ch.syn_buf.to_unsafe
      proto = QMFKernel.proto.to_unsafe
      syn_cos = QMFKernel.syn_cos
      syn_sin = QMFKernel.syn_sin
      dst = out_pcm.to_unsafe

      QMF_SLOTS.times do |slot|
        # Shift synthesis ring buffer right by 128 samples
        (1279).downto(128) do |i|
          v[i] = v[i - 128]
        end

        y_re = ch.y_re[slot].to_unsafe
        y_im = ch.y_im[slot].to_unsafe

        # Inverse 64-band complex modulation -> 128 real samples in v[0..127]
        128.times do |n|
          c_row = syn_cos[n].to_unsafe
          s_row = syn_sin[n].to_unsafe
          acc = 0.0
          HIGH_BANDS.times do |k|
            acc += y_re[k] * c_row[k] - y_im[k] * s_row[k]
          end
          v[n] = acc * (1.0 / 64.0)
        end

        # Polyphase window & overlap-add -> 64 output PCM samples
        out_base = slot * 64
        64.times do |m|
          acc = 0.0
          5.times do |j|
            acc += v[256 * j + m] * proto[128 * j + m]
            acc += v[256 * j + 192 + m] * proto[128 * j + 64 + m]
          end
          dst[out_base + m] = acc
        end
      end
    end
  end
end
