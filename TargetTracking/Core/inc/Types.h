#pragma once
#include <vector>	// 动态数组存储像素
#include <cstdint>

namespace tt {
	struct Image {
		int width = 0;
		int height = 0;
		std::vector<unsigned char> data;
		const unsigned char at(int x, int y) { return data[(size_t)y * (size_t)width + x]; }
	};

	struct Rect {
		int x = 0, y = 0, w = 0, h = 0;
	};

	struct BBox {
		Rect rect;
		double score = 0.0;
	};

	struct TrackResult {
		Rect rect;
		uint8_t state = 0;	// 0:lost 1:accept 2:coast
	};
}