import json
import os
import re

# ===== 路径 =====
data_root = r"D:\壁画识别\data\raw"
image_root = r"D:\壁画识别\data\raw\壁画part1"

json_files = {
    "hebei": ("mural_caption/hebei_middle.json", "彩色_河北"),
    "henan": ("mural_caption/henan_final.json", "彩色_河南"),
    "shandong": ("mural_caption/shandong_final.json", "彩色_山东"),
    "shanxi": ("mural_caption/shanxi_final.json", "彩色_山西"),
    "shaxi_shang":("mural_caption/shaxi_shang_final.json", "彩色_陕西上"),
    "shaxi_xia": ("mural_caption/shaxi_xia_final.json", "彩色_陕西下"),
}

dynasty_years = {
    "秦": (-221, -206),
    "西楚": (-206, -202),
    "汉": (-202, 220),
    "三国":(220,280),
    "两晋":(265,420),
    "南北朝": (420, 589),
    "隋": (581, 618),
    "唐": (618, 907),
    "五代": (907, 960),
    "十国":(902,979),
    "辽": (907, 1125),
    "西夏": (1038, 1227),
    "金": (1115, 1234),
    "宋": (960, 1279),
    "元": (1271, 1368),
    "明": (1368, 1644),
    "清": (1636, 1912),
}

# ===== 朝代映射=====
dynasty_list = [
    "秦","汉","三国",
    "南北朝","隋","五代","唐","十国","辽","金","宋",
    "元","明","清"
]

dynasty_map = {d: i for i, d in enumerate(dynasty_list)}

# ===== 提取年份函数=====
def extract_year(text):
    if not text:
        return None

    # ===== 优先括号 =====
    match = re.search(r'\((.*?)年\)', text)
    if match:
        year_text = match.group(1)
    else:
        # 直接匹配 “xxx年”
        match = re.search(r'(\d{1,4})年', text)
        if match:
            return int(match.group(1))
        else:
            # 匹配 1264-1294
            match = re.search(r'(\d{3,4})[-~](\d{2,4})', text)
            if match:
                return int(match.group(1))  # 取起始年
            return None

    # 处理公元前
    year_text = year_text.replace("公元前", "-")
    year_text = year_text.replace("前", "-")
    year_text = year_text.replace("公元", "")

    year_match = re.search(r'-?\d+', year_text)
    if year_match:
        return int(year_match.group())

    return None

def extract_dynasty(text):
    if not text:
        return "未知"

    year = extract_year(text)
    candidates = []

    # ===== 秦 =====
    if "秦" in text:
        candidates.append("秦")

    # # ===== 西楚 =====
    # if "西楚" in text:
    #     candidates.append("西楚")

    # ===== 三国 =====
    if any(x in text for x in ["三国","曹魏"]):
        candidates.append("三国")

    # ===== 汉 =====
    if ("汉" in text or "新" in text) and "北汉" not in text:
        candidates.append("汉")


    # # ===== 两晋 =====
    # if any(x in text for x in ["西晋", "东晋"]):
    #     candidates.append("两晋")

    # ===== 南北朝 =====
    if any(x in text for x in [
        "北齐", "南齐", "北魏", "东魏", "西魏",
        "北周", "北朝", "南朝"
    ]):
        candidates.append("南北朝")

    # ===== 隋 =====
    if "隋" in text:
        candidates.append("隋")

    # ===== 五代 =====
    if any(x in text for x in ["五代", "同光"]):
        candidates.append("五代")

    # ===== 唐 =====
    if any(x in text for x in [
        "唐", "武周", "神龙", "开元", "天宝",
        "大历", "贞观"
    ]):
        candidates.append("唐")

    # ===== 十国 =====
    if "北汉" in text or "十国" in text:
        candidates.append("十国")

    # ===== 辽 =====
    if any(x in text for x in ["辽", "天庆"]):
        candidates.append("辽")

    # # ===== 西夏 =====
    # if "西夏" in text or "夏" in text:
    #     candidates.append("西夏")

    # ===== 金 =====
    if "金" in text:
        candidates.append("金")

    # ===== 宋 =====
    if any(x in text for x in ["宋", "北宋", "南宋"]):
        candidates.append("宋")

    # ===== 元 =====
    if "元" in text:
        candidates.append("元")

    # ===== 明 =====
    if "明" in text:
        candidates.append("明")

    # ===== 清 =====
    if "清" in text:
        candidates.append("清")

    # ===== 没有候选 =====
    if not candidates:
        if year is not None:
            for d, (start, end) in dynasty_years.items():
                if start <= year <= end:
                    return d

        return "未知"

    if candidates:
        return candidates[0]

    if year is None:
        return candidates[0] if candidates else "未知"

    # ===== 年份校验=====
    for d in candidates:
        if d in dynasty_years:
            start, end = dynasty_years[d]
            if start <= year <= end:
                return d

    for d, (start, end) in dynasty_years.items():
        if start <= year <= end:
            return d

    return candidates[0]

def build_dataset():
    dataset = []
    unknown_list = []

    for region, (json_path, img_folder) in json_files.items():
        full_json_path = os.path.join(data_root, json_path)
        full_img_folder = os.path.join(image_root, img_folder)

        # ===== 读取图片文件=====
        files = os.listdir(full_img_folder)
        files_map = {f.lower(): f for f in files}

        with open(full_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        count = 0
        missing = 0

        for item in data:
            img_name = item.get("image")

            # ===== 跳过没有image的 =====
            if img_name is None:
                continue

            # ===== 统一小写匹配 =====
            img_name_lower = img_name.lower()

            if img_name_lower in files_map:
                real_name = files_map[img_name_lower]
                img_path = os.path.join(full_img_folder, real_name)

                # ===== 处理朝代 =====
                create_time = item.get("create year", "")
                dynasty = extract_dynasty(create_time)

                if dynasty in dynasty_map:
                    label = dynasty_map[dynasty]
                    dataset.append((img_path, label))
                    count += 1
                else:
                    unknown_list.append({
                        "image": img_name,
                        "create_time": create_time,
                        "parsed_dynasty": dynasty,
                        "region": region
                    })
            else:
                missing += 1
                print(f"找不到图片: {img_name} ({region})")

        print(f"{region} → 成功:{count}  缺失:{missing}")

    from collections import Counter

    labels = [label for _, label in dataset]
    print("类别分布:", Counter(labels))

    print("总数据量:", len(dataset))
    print("未识别数量:", len(unknown_list))

    os.makedirs("outputs", exist_ok=True)

    with open("outputs/unknown_data.json", "w", encoding="utf-8") as f:
        json.dump(unknown_list, f, ensure_ascii=False, indent=2)

    print("未识别数据已保存到 outputs/unknown_data.json")

    return dataset

if __name__ == "__main__":
    dataset = build_dataset()