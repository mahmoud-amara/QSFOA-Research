import numpy as np
np.random.default_rng(12345).random(12_000_000).astype("<f8").tofile("stream.bin")
np.random.default_rng(999).random((300, 30)).astype("<f8").tofile("points.bin")
