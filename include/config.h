#ifndef CONFIG_H
#define CONFIG_H

#include "armor_detector.h"
#include "pose_solver.h"

#include <string>
#include <vector>

namespace armor_vision {

// ===========================================================================
//  参数文件（YAML）
// ===========================================================================
//
// 目的：把原本写死在代码里的可调项（检测阈值、装甲板尺寸、相机内参、输出路径、
// 采样策略）搬到 YAML 里，改参数只改文本、不重新编译。
//
// 优先级：命令行  >  YAML  >  代码里的默认值
// 也就是说 YAML 只负责“改默认值”，命令行永远能临时覆盖它。
//
// 设计约定：
//   * 每个段都是可选的，缺省就用代码默认值；
//   * 给了就要给全（例如 camera 里只要出现 fx，就必须把 fx/fy/cx/cy/width/height
//     都写齐），不做“部分覆盖”，避免出现一半来自 YAML、一半来自默认值的混合状态；
//   * 未知字段只警告、不报错（方便留注释掉的草稿），但会打印出来，防止拼写错误石沉大海。
struct ParamFile
{
    std::string path;                        // 从哪个文件读的（日志用）

    // ---- run：运行模式与输入 ----
    std::string mode;                        // image | video | validate（空 = 不指定）
    std::string input;                       // 输入图片/视频路径
    int max_frames = -1;                     // -1 = 文件没写；0 = 全部帧

    // ---- camera：相机参数来源或直接给内参 ----
    std::string calib;                       // doc | params（空 = 不指定）
    bool has_intrinsics = false;             // 文件里直接给了 fx/fy/cx/cy/width/height
    CameraIntrinsics camera;

    // ---- model：装甲板真实尺寸（米）----
    bool has_model = false;
    ArmorModel model;

    // ---- detector：检测阈值 ----
    std::string detector_preset;             // video | default（空 = 跟随 --detector）
    bool has_detector = false;               // 文件里有 detector 段（哪怕只写了一项）
    DetectorParams detector;

    // ---- output：输出路径 ----
    std::string out_video;
    std::string csv;
    std::string snapshot_dir;
    std::string validation_md;
    std::vector<std::string> codecs;         // 例如 [H264, XVID, MJPG]

    // ---- pnp / snapshot：阈值与采样 ----
    double suspicious_reproj_px = 5.0;
    bool has_suspicious = false;
    int snapshot_min_gap = 350;
    int max_snapshots = 12;

    // 解析过程中收集的“非致命”提示（未知字段等），由调用方打印。
    std::vector<std::string> warnings;

    bool Empty() const
    {
        return mode.empty() && input.empty() && calib.empty() && !has_intrinsics &&
               !has_model && !has_detector && out_video.empty() && csv.empty() &&
               snapshot_dir.empty() && validation_md.empty() && codecs.empty() &&
               max_frames < 0 && !has_suspicious;
    }
};

// 读取并校验 YAML。成功返回 true；失败时 error 里有可以直接打印的中文原因。
// 文件不存在、语法错误、字段类型不对、必填字段缺失，都算失败。
bool LoadParamFile(const std::string& path, ParamFile* out, std::string* error);

}  // namespace armor_vision

#endif
