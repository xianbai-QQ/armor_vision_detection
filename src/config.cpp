#include "config.h"

#include <yaml-cpp/yaml.h>

#include <initializer_list>
#include <stdexcept>
#include <string>

namespace armor_vision {

namespace {

// 字段存在就赋给 out，不存在就保持 out 原来的值（= 代码默认值）。
template <typename T>
void ReadIf(const YAML::Node& node, const char* key, T* out)
{
    if (!node || !node[key] || !node[key].IsScalar())
    {
        return;
    }
    *out = node[key].as<T>();
}

// 把 node 的键和已知列表比对，不认识的收集成警告（不中止解析）。
// 作用是防止“阈值名字拼错 → 静默用了默认值 → 调半天没效果”。
void CheckKnownKeys(const YAML::Node& node, std::initializer_list<const char*> known,
                    const std::string& where, std::vector<std::string>* warnings)
{
    if (!node || !node.IsMap())
    {
        return;
    }
    for (const auto& item : node)
    {
        if (!item.first.IsScalar())
        {
            continue;
        }
        const std::string key = item.first.as<std::string>();
        bool hit = false;
        for (const char* name : known)
        {
            if (key == name)
            {
                hit = true;
                break;
            }
        }
        if (!hit)
        {
            warnings->push_back(where + " 下有未知字段：" + key);
        }
    }
}

ArmorColor ParseColor(const std::string& name)
{
    if (name == "red") return ArmorColor::Red;
    if (name == "blue") return ArmorColor::Blue;
    if (name == "orange") return ArmorColor::Orange;
    if (name == "unknown") return ArmorColor::Unknown;
    throw std::runtime_error("detector.target_color 只能是 red/blue/orange/unknown，收到：" + name);
}

void ReadHsvRange(const YAML::Node& node, HsvRange* range)
{
    if (!node)
    {
        return;
    }
    if (!node.IsSequence() || node.size() != 6)
    {
        throw std::runtime_error("detector.target_range 必须是 6 个整数：[h_min, s_min, v_min, h_max, s_max, v_max]");
    }
    range->h_min = node[0].as<int>();
    range->s_min = node[1].as<int>();
    range->v_min = node[2].as<int>();
    range->h_max = node[3].as<int>();
    range->s_max = node[4].as<int>();
    range->v_max = node[5].as<int>();
}

// 相机段：要么只写 calib（选预设），要么把 fx/fy/cx/cy/width/height 全写齐。
// 不提供“只改 cx”这种部分覆盖，避免出现一半 YAML、一半默认的参数组合。
void ReadCamera(const YAML::Node& cam, const std::string& path, ParamFile* out)
{
    if (!cam)
    {
        return;
    }
    CheckKnownKeys(cam, {"calib", "fx", "fy", "cx", "cy", "width", "height",
                         "k1", "k2", "p1", "p2", "k3"},
                   "camera", &out->warnings);
    ReadIf(cam, "calib", &out->calib);

    const bool any_intrinsic = cam["fx"] || cam["fy"] || cam["cx"] || cam["cy"];
    if (!any_intrinsic)
    {
        return;
    }

    for (const char* key : {"fx", "fy", "cx", "cy", "width", "height"})
    {
        if (!cam[key])
        {
            throw std::runtime_error(std::string("camera 里一旦写了内参，就必须把 fx/fy/cx/cy/width/height 写齐，缺少：") + key);
        }
    }

    CameraIntrinsics camera;
    camera.name = "YAML " + path;
    camera.width = cam["width"].as<int>();
    camera.height = cam["height"].as<int>();
    camera.K = (cv::Mat_<double>(3, 3) <<
                cam["fx"].as<double>(), 0.0, cam["cx"].as<double>(),
                0.0, cam["fy"].as<double>(), cam["cy"].as<double>(),
                0.0, 0.0, 1.0);

    // 畸变系数缺省为 0（等于没有畸变），写了就按 k1,k2,p1,p2,k3 的顺序取。
    double k1 = 0.0, k2 = 0.0, p1 = 0.0, p2 = 0.0, k3 = 0.0;
    ReadIf(cam, "k1", &k1);
    ReadIf(cam, "k2", &k2);
    ReadIf(cam, "p1", &p1);
    ReadIf(cam, "p2", &p2);
    ReadIf(cam, "k3", &k3);
    camera.D = (cv::Mat_<double>(1, 5) << k1, k2, p1, p2, k3);

    out->camera = camera;
    out->has_intrinsics = true;
}

void ReadModel(const YAML::Node& model, ParamFile* out)
{
    if (!model)
    {
        return;
    }
    CheckKnownKeys(model, {"width", "height"}, "model", &out->warnings);
    for (const char* key : {"width", "height"})
    {
        if (!model[key])
        {
            throw std::runtime_error(std::string("model 段必须同时给出 width 和 height，缺少：") + key);
        }
    }
    ArmorModel armor;
    armor.width = model["width"].as<double>();
    armor.height = model["height"].as<double>();
    if (armor.width <= 0.0 || armor.height <= 0.0)
    {
        throw std::runtime_error("model.width / model.height 必须是正数（单位米）");
    }
    out->model = armor;
    out->has_model = true;
}

void ReadDetector(const YAML::Node& det, ParamFile* out)
{
    if (!det)
    {
        return;
    }
    out->has_detector = true;

    CheckKnownKeys(det,
                   {"preset", "target_range", "target_color", "blur_kernel", "morph_kernel",
                    "min_light_area", "max_light_area", "min_light_aspect", "max_light_aspect",
                    "max_length_ratio", "max_angle_diff", "min_spacing_ratio", "max_spacing_ratio",
                    "max_baseline_tilt", "max_perp_error", "min_armor_aspect", "max_armor_aspect"},
                   "detector", &out->warnings);

    ReadIf(det, "preset", &out->detector_preset);

    // 起点：写好 preset 就按预设来，否则沿用视频那套（与 --detector 的默认值一致）。
    DetectorParams params =
        (out->detector_preset == "default") ? DetectorParams{} : VideoDetectorParams();

    ReadHsvRange(det["target_range"], &params.target_range);
    if (det["target_color"])
    {
        params.target_color = ParseColor(det["target_color"].as<std::string>());
    }
    ReadIf(det, "blur_kernel", &params.blur_kernel);
    ReadIf(det, "morph_kernel", &params.morph_kernel);
    ReadIf(det, "min_light_area", &params.min_light_area);
    ReadIf(det, "max_light_area", &params.max_light_area);
    ReadIf(det, "min_light_aspect", &params.min_light_aspect);
    ReadIf(det, "max_light_aspect", &params.max_light_aspect);
    ReadIf(det, "max_length_ratio", &params.max_length_ratio);
    ReadIf(det, "max_angle_diff", &params.max_angle_diff);
    ReadIf(det, "min_spacing_ratio", &params.min_spacing_ratio);
    ReadIf(det, "max_spacing_ratio", &params.max_spacing_ratio);
    ReadIf(det, "max_baseline_tilt", &params.max_baseline_tilt);
    ReadIf(det, "max_perp_error", &params.max_perp_error);
    ReadIf(det, "min_armor_aspect", &params.min_armor_aspect);
    ReadIf(det, "max_armor_aspect", &params.max_armor_aspect);

    out->detector = params;
}

void ReadOutput(const YAML::Node& output, ParamFile* out)
{
    if (!output)
    {
        return;
    }
    CheckKnownKeys(output, {"video", "csv", "snapshots", "md", "codecs"}, "output",
                   &out->warnings);
    ReadIf(output, "video", &out->out_video);
    ReadIf(output, "csv", &out->csv);
    ReadIf(output, "snapshots", &out->snapshot_dir);
    ReadIf(output, "md", &out->validation_md);

    const YAML::Node codecs = output["codecs"];
    if (codecs && codecs.IsSequence())
    {
        out->codecs.clear();
        for (const auto& item : codecs)
        {
            out->codecs.push_back(item.as<std::string>());
        }
    }
}

void ReadRun(const YAML::Node& run, ParamFile* out)
{
    if (!run)
    {
        return;
    }
    CheckKnownKeys(run, {"mode", "input", "max_frames"}, "run", &out->warnings);
    ReadIf(run, "mode", &out->mode);
    ReadIf(run, "input", &out->input);
    ReadIf(run, "max_frames", &out->max_frames);

    if (!out->mode.empty() && out->mode != "image" && out->mode != "video" &&
        out->mode != "validate")
    {
        throw std::runtime_error("run.mode 只能是 image / video / validate，收到：" + out->mode);
    }
}

void ReadPnp(const YAML::Node& pnp, ParamFile* out)
{
    if (!pnp)
    {
        return;
    }
    CheckKnownKeys(pnp, {"suspicious_reproj_px"}, "pnp", &out->warnings);
    if (pnp["suspicious_reproj_px"])
    {
        out->suspicious_reproj_px = pnp["suspicious_reproj_px"].as<double>();
        out->has_suspicious = true;
    }
}

void ReadSnapshot(const YAML::Node& snapshot, ParamFile* out)
{
    if (!snapshot)
    {
        return;
    }
    CheckKnownKeys(snapshot, {"min_gap", "max_snapshots"}, "snapshot", &out->warnings);
    ReadIf(snapshot, "min_gap", &out->snapshot_min_gap);
    ReadIf(snapshot, "max_snapshots", &out->max_snapshots);
}

}  // namespace

bool LoadParamFile(const std::string& path, ParamFile* out, std::string* error)
{
    if (out == nullptr)
    {
        if (error) *error = "内部错误：out 为空";
        return false;
    }

    YAML::Node root;
    try
    {
        root = YAML::LoadFile(path);
    }
    catch (const YAML::Exception& e)
    {
        if (error) *error = "读取参数文件失败：" + path + "\n  " + e.what();
        return false;
    }

    if (!root.IsMap())
    {
        if (error) *error = "参数文件顶层必须是映射（key: value 形式）：" + path;
        return false;
    }

    ParamFile file;
    file.path = path;

    try
    {
        CheckKnownKeys(root, {"run", "camera", "model", "detector", "output", "pnp", "snapshot"},
                       "顶层", &file.warnings);
        ReadRun(root["run"], &file);
        ReadCamera(root["camera"], path, &file);
        ReadModel(root["model"], &file);
        ReadDetector(root["detector"], &file);
        ReadOutput(root["output"], &file);
        ReadPnp(root["pnp"], &file);
        ReadSnapshot(root["snapshot"], &file);
    }
    catch (const std::exception& e)
    {
        if (error) *error = "参数文件内容有误：" + path + "\n  " + e.what();
        return false;
    }

    *out = file;
    return true;
}

}  // namespace armor_vision
