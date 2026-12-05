# 自瞄项目架构设计

## Hsv类

- HsvRange
  1. H_min, max
  2. S_min, max
  3. V_min, max
- HsvProcessor
  - Public
    1. SetRange()
    2. SetBlurKernel()
    3. cv::Mat MakeMask()
  - Private
    1. range1, range2, bool use_two_range
    2. blur_kernel

## Morphology类

- Morphologyprocessor
  - public
    1. SetKernelSize()
    2. Erode, Dilate, Open, Close
  - private
    1. kernel_size

## 数据结构类

- color枚举类
    1. red, blue, orange, ...
- DetectorParams
    1. target_(range, color)
    2. (blur, morph)_kernel
    3. 灯条筛选
       1. area面积(max, min)
       2. aspect——l/w(max, min)
    4. 灯条配对
       1. length_ratio
       2. angle_diff
       3. spacing_ratio——d/w(max, min)
       4. baseline_diff(max)
       5. perp_error(max)
       6. armor_aspect(max, min)
    5. 灯条lightbar
       1. rect
       2. center
       3. length, width, angle
       4. color
    6. 装甲板Armor
       1. valid
       2. array<Point2f, 4> corners
       3. rect
       4. center
       5. height, width
       6. color
       7. bar_number(left, right)
    7. 输出结果Result
       1. aromors
       2. light_bars
       3. color_mask
       4. cleaned_mask

## 检测器

- FindLightBars
- MatchArmors
- ArmorDetector

## utilitis通用工具

- SaveImage
- ColorName

---

## 装甲板识别的具体实现

### 1.灯条识别

1. 定义外轮廓存储数组`std::vector<std::vector<cv::Point>> contours;`
2. 在mask图里和查找所有外轮廓`cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);`
3. 经过四层筛选，筛选出灯条，
```C++
    for (const auto& contour : contours)
    {
        // 2. 面积：太小的当噪点，太大的当背景结构
        const double area = cv::contourArea(contour);
        if (area < params.min_light_area || area > params.max_light_area)
        {
            continue;
        }

        // 3. 长宽比：灯条是细长的
        const cv::RotatedRect rect = cv::minAreaRect(contour);
        const float long_side = std::max(rect.size.width, rect.size.height);
        const float short_side = std::min(rect.size.width, rect.size.height);
        if (short_side < 1.0f)
        {
            continue;
        }

        const float aspect = long_side / short_side;
        if (aspect < params.min_light_aspect || aspect > params.max_light_aspect)
        {
            continue;
        }

        // 4. 方向：灯条在图像里是竖着的，所以外接框的高度必须大于宽度
        const cv::Rect bbox = cv::boundingRect(contour);
        if (bbox.height <= bbox.width)
        {
            continue;
        }

        LightBar bar;
        bar.rect = rect;
        bar.center = rect.center;
        bar.length = long_side;
        bar.width = short_side;
        bar.angle = TiltDegrees(rect);
        bar.color = color;
        bars.push_back(bar);
    }
```
