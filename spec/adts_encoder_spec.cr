require "spec"
require "../src/kino-aac"

private def adts_pearson_correlation(
  actual : Slice(Float32),
  reference : Slice(Float32),
  channels : Int32,
  channel : Int32,
  start_frame : Int32,
  end_frame : Int32,
  lag : Int32,
) : Float64
  sum_a = 0.0
  sum_r = 0.0
  count = end_frame - start_frame
  return 0.0 if count <= 0

  (start_frame...end_frame).each do |frame|
    sum_a += actual[(frame + lag) * channels + channel].to_f64
    sum_r += reference[frame * channels + channel].to_f64
  end
  mean_a = sum_a / count
  mean_r = sum_r / count

  num = 0.0
  den_a = 0.0
  den_r = 0.0
  (start_frame...end_frame).each do |frame|
    da = actual[(frame + lag) * channels + channel].to_f64 - mean_a
    dr = reference[frame * channels + channel].to_f64 - mean_r
    num += da * dr
    den_a += da * da
    den_r += dr * dr
  end
  denom = Math.sqrt(den_a * den_r)
  denom > 1.0e-12 ? (num / denom) : 0.0
end

private def adts_best_correlation(
  actual : Slice(Float32),
  reference : Slice(Float32),
  channels : Int32,
  channel : Int32,
  start_frame : Int32,
  end_frame : Int32,
  lags : Range(Int32, Int32) = 1016..1032,
) : Float64
  best = -1.0
  lags.each do |lag|
    next if start_frame + lag < 0 || (end_frame + lag) * channels > actual.size
    c = adts_pearson_correlation(actual, reference, channels, channel, start_frame, end_frame, lag)
    best = c if c > best
  end
  best
end

private def decode_adts_with_ffmpeg(adts_bytes : Bytes) : Slice(Float32)
  ffmpeg = Process.find_executable("ffmpeg") || "/opt/homebrew/bin/ffmpeg"
  stdout = IO::Memory.new
  err = IO::Memory.new
  st = Process.run(
    ffmpeg,
    args: ["-v", "warning", "-f", "aac", "-i", "pipe:0", "-f", "f32le", "-"],
    input: IO::Memory.new(adts_bytes),
    output: stdout,
    error: err,
  )
  err.to_s.strip.should eq("")
  st.success?.should be_true
  raw = stdout.to_slice
  Slice(Float32).new(raw.size // 4) do |i|
    IO::ByteFormat::LittleEndian.decode(Float32, raw[i * 4, 4])
  end
end

describe Kino::AAC do
  it "writes independently decodable ADTS without the Kino umbrella" do
    pcm = Slice(Float32).new(2048, 0.0_f32)
    io = IO::Memory.new
    Kino::AAC.encode_adts(io, pcm, sample_rate: 44100, channels: 1)
    io.rewind
    decoded = Kino::AAC.decode_adts(io)
    decoded.sample_rate.should eq(44100)
    decoded.channels.should eq(1)
    decoded.samples.size.should be >= 2048
  end

  it "builds and parses AudioSpecificConfig for 1..6 and 8 channels across all standard sample rates" do
    rates = [8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 64_000, 88_200, 96_000]
    [1, 2, 3, 4, 5, 6, 8].each do |ch|
      rates.each do |rate|
        asc = Kino::AAC::Tables.audio_specific_config(rate, ch)
        parsed = Kino::AAC::AudioSpecificConfig.parse(asc)
        parsed.object_type.should eq(2)
        parsed.sample_rate.should eq(rate)
        parsed.channels.should eq(ch)
      end
    end

    expect_raises(ArgumentError) { Kino::AAC::Tables.audio_specific_config(48_000, 0) }
    expect_raises(ArgumentError) { Kino::AAC::Tables.audio_specific_config(48_000, 7) }
    expect_raises(ArgumentError) { Kino::AAC::Tables.audio_specific_config(48_000, 9) }
  end

  it "encodes multi-channel (1, 2, 3, 4, 5, 6/5.1, 8/7.1) AAC-LC in SMPTE order matching Kino and ffmpeg (>0.98 correlation per channel)" do
    rate = 48_000
    frames = 12_288
    channel_freqs = [220.0, 330.0, 440.0, 80.0, 550.0, 660.0, 770.0, 880.0]

    [
      {1, 128_000},
      {2, 192_000},
      {3, 256_000},
      {4, 320_000},
      {5, 384_000},
      {6, 448_000},
      {8, 576_000},
    ].each do |channels, bitrate|
      input = Slice(Float32).new(frames * channels) do |idx|
        f = idx // channels
        ch = idx % channels
        # Put 80 Hz on LFE (ch 3 in 5.1/7.1); distinct tones on every other channel
        freq = (channels >= 6 && ch == 3) ? 80.0 : channel_freqs[ch]
        (0.35 * Math.sin(2.0 * Math::PI * freq * f / rate + ch * 0.3)).to_f32
      end

      # 1. Raw frames via Encoder + FrameDecoder
      enc = Kino::AAC::Encoder.new(sample_rate: rate, channels: channels, bitrate: bitrate)
      raw_packets = enc.encode_interleaved(input)
      raw_packets.concat(enc.flush)
      frame_dec = Kino::AAC::FrameDecoder.new(enc.audio_specific_config)
      raw_out = Array(Float32).new(raw_packets.size * 1024 * channels)
      raw_packets.each { |pkt| raw_out.concat(frame_dec.decode_frame(pkt)) }
      raw_slice = Slice(Float32).new(raw_out.size) { |i| raw_out[i] }

      # 2. ADTS via encode_adts + ADTSDecoder + ffmpeg
      adts_io = IO::Memory.new
      Kino::AAC.encode_adts(adts_io, input, sample_rate: rate, channels: channels, bitrate: bitrate)
      adts_bytes = adts_io.to_slice

      kino_dec = Kino::AAC.decode_adts(IO::Memory.new(adts_bytes))
      kino_dec.sample_rate.should eq(rate)
      kino_dec.channels.should eq(channels)

      ff_pcm = decode_adts_with_ffmpeg(adts_bytes)
      ff_frames = ff_pcm.size // channels
      ff_frames.should be >= frames

      channels.times do |ch|
        c_raw = adts_best_correlation(raw_slice, input, channels, ch, 2048, frames - 2048)
        c_adts = adts_best_correlation(kino_dec.samples, input, channels, ch, 2048, frames - 2048)
        c_ff = adts_best_correlation(ff_pcm, input, channels, ch, 2048, frames - 2048)
        c_raw.should be > 0.98
        c_adts.should be > 0.98
        c_ff.should be > 0.98
      end
    end
  end

  it "encodes all 12 standard MPEG-4 AAC sample rates (8 kHz .. 96 kHz) matching Kino and ffmpeg (>0.98 correlation)" do
    rates = [8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 64_000, 88_200, 96_000]
    frames = 12_288

    rates.each do |rate|
      bitrate = Math.max(64_000, (rate * 4).clamp(64_000, 320_000))
      input = Slice(Float32).new(frames * 2) do |idx|
        f = idx // 2
        ch = idx % 2
        freq = ch == 0 ? 440.0 : 660.0
        (0.35 * Math.sin(2.0 * Math::PI * freq * f / rate)).to_f32
      end

      adts_io = IO::Memory.new
      Kino::AAC.encode_adts(adts_io, input, sample_rate: rate, channels: 2, bitrate: bitrate)
      adts_bytes = adts_io.to_slice

      kino_dec = Kino::AAC.decode_adts(IO::Memory.new(adts_bytes))
      kino_dec.sample_rate.should eq(rate)
      kino_dec.channels.should eq(2)

      ff_pcm = decode_adts_with_ffmpeg(adts_bytes)
      (ff_pcm.size // 2).should be >= frames

      2.times do |ch|
        c_kino = adts_best_correlation(kino_dec.samples, input, 2, ch, 2048, frames - 2048)
        c_ff = adts_best_correlation(ff_pcm, input, 2, ch, 2048, frames - 2048)
        c_kino.should be > 0.98
        c_ff.should be > 0.98
      end
    end
  end
end
