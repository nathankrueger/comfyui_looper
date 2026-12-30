import wave

import numpy as np
import pytest
from PIL import Image

from image_processing.animator import _load_video_frame, get_image_paths, make_gif, make_mp4
from utils.fft import WaveFile
from utils.util import parse_params

SAMPLE_RATE = 44100


def _tone(hz, seconds=4, amplitude=10000):
    return np.sin(2 * np.pi * hz * np.arange(SAMPLE_RATE * seconds) / SAMPLE_RATE) * amplitude


class TestFrequencyRanges:
    @pytest.mark.parametrize('hz, loudest', [(60, 0), (1000, 1), (5000, 2)])
    def test_ranges_are_in_hz(self, hz, loudest):
        ranges = [(20, 200), (500, 1500), (4000, 6000)]
        powers = WaveFile(_tone(hz), SAMPLE_RATE).get_power_in_freq_ranges(0, 50, ranges)
        assert int(np.argmax(powers)) == loudest
        assert powers[loudest] > 1000 * max(p for i, p in enumerate(powers) if i != loudest)

    def test_loud_stereo_does_not_overflow(self, tmp_path):
        """Two loud 16-bit channels add up to more than 16 bits can hold."""
        mono = _tone(440, seconds=1, amplitude=30000).astype(np.int16)
        path = tmp_path / 'loud.wav'
        with wave.open(str(path), 'wb') as f:
            f.setnchannels(2)
            f.setsampwidth(2)
            f.setframerate(SAMPLE_RATE)
            f.writeframes(np.column_stack([mono, mono]).tobytes())
        assert np.allclose(WaveFile.get_wavefile(str(path)).samples, mono)


@pytest.fixture
def frames_without_image_zero(tmp_path):
    folder = tmp_path / 'frames'
    folder.mkdir()
    for i in range(1, 11):
        Image.new('RGB', (201, 101), (i * 20, 0, 0)).save(folder / f'loop_img_{i:06}.png')
    return str(folder)


class TestExport:
    def test_frame_range_uses_image_numbers(self, frames_without_image_zero):
        paths = get_image_paths(frames_without_image_zero, {'start_frame': '3', 'end_frame': '5'})
        assert [p[-5] for p in paths] == ['3', '4', '5']

    def test_video_frames_fit_max_dim_with_even_sides(self, frames_without_image_zero):
        path = get_image_paths(frames_without_image_zero)[0]
        assert _load_video_frame(path, 100).shape == (50, 100, 3)
        assert _load_video_frame(path, 4096).shape == (100, 200, 3)

    def test_gif_has_each_frame_once(self, frames_without_image_zero, tmp_path):
        out = str(tmp_path / 'a.gif')
        make_gif(frames_without_image_zero, out, {'frame_delay': '100'})
        with Image.open(out) as gif:
            assert gif.n_frames == 10

    @pytest.mark.parametrize('delay_ms', [110, 1500])
    def test_video_lasts_as_long_as_its_frame_delay_says(self, frames_without_image_zero, tmp_path, delay_ms):
        from moviepy import VideoFileClip
        out = str(tmp_path / 'a.mp4')
        make_mp4(frames_without_image_zero, out, {'frame_delay': str(delay_ms), 'max_dim': '100'})
        with VideoFileClip(out) as clip:
            assert clip.duration == pytest.approx(10 * delay_ms / 1000, rel=0.006)
            assert tuple(clip.size) == (100, 50)


def test_params_keep_colons_in_values():
    params = ['mp3_file:C:\\music\\a.mp3', 'max_dim:768', 'bounce']
    assert parse_params(params) == {'mp3_file': 'C:\\music\\a.mp3', 'max_dim': '768', 'bounce': None}
