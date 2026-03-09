import os
import re
import json
import base64
from io import BytesIO
from typing import Optional, List, Tuple
from PIL import Image
import requests


def define_grounding_tool() -> List[dict]:
    """定义GUI Grounding工具（严格遵循vLLM 0.17.0的tools格式）"""
    return [
        {
            "type": "function",
            "function": {
                "name": "gui_grounding",
                "description": "定位GUI界面中指定元素的边界框坐标",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "x1": {"type": "integer", "description": "目标元素左上角x坐标"},
                        "y1": {"type": "integer", "description": "目标元素左上角y坐标"},
                        "x2": {"type": "integer", "description": "目标元素右下角x坐标"},
                        "y2": {"type": "integer", "description": "目标元素右下角y坐标"}
                    },
                    "required": ["x1", "y1", "x2", "y2"],
                    "additionalProperties": False
                }
            }
        }
    ]


def compress_image_and_to_base64(
    image_path: str,
    max_width: int = 800,
    quality: int = 70
) -> Tuple[Optional[str], Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    """
    压缩图片并转为Base64（核心：减少tokens占用）
    - 等比例缩放：宽≤800px，高自动缩放
    - 降低画质：减少Base64编码长度
    Returns:
        (base64_str, original_size, compressed_size)
    """
    try:
        with open(image_path, "rb") as f:
            img = Image.open(f).convert("RGB")
        
        original_width, original_height = img.size
        original_size = (original_width, original_height)
        
        width, height = img.size
        if width > max_width:
            ratio = max_width / width
            new_height = int(height * ratio)
            img = img.resize((max_width, new_height), Image.Resampling.LANCZOS)
        
        compressed_width, compressed_height = img.size
        compressed_size = (compressed_width, compressed_height)
        
        buffer = BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        base64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
        
        original_file_size = os.path.getsize(image_path) / 1024
        compressed_file_size = len(base64_str) * 3/4 / 1024
        print(f"✅ 图片压缩完成：")
        print(f"  - 原始大小：{original_file_size:.1f} KB")
        print(f"  - 压缩后：{compressed_file_size:.1f} KB")
        print(f"  - 压缩率：{(1 - compressed_file_size/original_file_size)*100:.1f}%")
        print(f"  - 原始尺寸：{original_width}x{original_height}")
        print(f"  - 压缩后尺寸：{compressed_width}x{compressed_height}")
        
        return base64_str, original_size, compressed_size
    except Exception as e:
        print(f"❌ 图片压缩失败：{str(e)}")
        return None, None, None


class Qwen35CustomModel:
    def __init__(self):
        self.api_base = os.environ.get("QWEN_API_BASE", "http://localhost:8000/v1")
        self.api_key = os.environ.get("QWEN_API_KEY", "")
        self.model_path = os.environ.get("QWEN_MODEL_PATH", "")
        self.override_generation_config = {
            "temperature": 0.0,
            "max_tokens": 1024
        }
        self.current_image_size = None

    def load_model(self, model_name_or_path=None):
        pass

    def set_generation_config(self, **kwargs):
        self.override_generation_config.update(kwargs)
        if "max_new_tokens" in self.override_generation_config:
            self.override_generation_config["max_tokens"] = self.override_generation_config["max_new_tokens"]
            del self.override_generation_config["max_new_tokens"]

    def normalize_coordinates(self, bbox: List[int], img_size: Tuple[int, int]) -> List[float]:
        """
        将像素坐标归一化到 [0, 1] 范围
        Args:
            bbox: [x1, y1, x2, y2] 像素坐标
            img_size: (width, height) 图片尺寸
        Returns:
            [x1, y1, x2, y2] 归一化坐标
        """
        width, height = img_size
        x1 = bbox[0] / width
        y1 = bbox[1] / height
        x2 = bbox[2] / width
        y2 = bbox[3] / height
        
        normalized_bbox = [x1, y1, x2, y2]
        print(f"  - 归一化前：{bbox} (像素)")
        print(f"  - 归一化后：{[f'{x:.4f}' for x in normalized_bbox]}")
        
        return normalized_bbox

    def call_qwen_grounding_api(
        self,
        api_base: str,
        api_key: str,
        model_path: str,
        user_instruction: str,
        image_base64: str,
        temperature: float = 0.0,
        max_tokens: int = 1024
    ) -> Optional[dict]:
        """
        调用Qwen3.5的GUI Grounding接口（适配vLLM 0.17.0格式）
        """
        tools = define_grounding_tool()

        payload = {
            "model": model_path,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是专业的GUI元素定位助手，仅能使用提供的gui_grounding工具回答问题。"
                        "必须严格按照工具调用格式返回坐标，禁止直接输出文本描述。"
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"图片Base64编码：{image_base64}\n"
                        f"指令：{user_instruction}"
                    )
                }
            ],
            "tools": tools,
            "tool_choice": "auto",
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        try:
            response = requests.post(
                url=f"{api_base}/chat/completions",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}"
                },
                data=json.dumps(payload),
                timeout=60
            )
            response.raise_for_status()
            response_data = response.json()
            return response_data

        except requests.exceptions.ConnectionError:
            print(f"❌ 连接失败：无法访问 {api_base}，请检查vLLM服务是否启动")
            return None
        except requests.exceptions.Timeout:
            print(f"❌ 请求超时：服务响应超过60秒")
            return None
        except requests.exceptions.HTTPError as e:
            print(f"❌ HTTP错误：{e}")
            if hasattr(response, "text"):
                print(f"❌ 响应内容：{response.text}")
            return None
        except Exception as e:
            print(f"❌ 未知错误：{str(e)}")
            return None

    def parse_grounding_result(self, response_data: dict) -> Optional[List[int]]:
        """
        解析GUI Grounding工具调用结果
        Returns:
            List[int]: 解析后的BBox像素坐标 [x1,y1,x2,y2] 或None
        """
        if not response_data:
            return None
        
        try:
            if "error" in response_data:
                print(f"❌ 服务端返回错误：{response_data['error']['message']}")
                return None
            
            assistant_msg = response_data["choices"][0]["message"]
            
            if "tool_calls" in assistant_msg and assistant_msg["tool_calls"]:
                for call in assistant_msg["tool_calls"]:
                    if call["function"]["name"] == "gui_grounding":
                        arguments = json.loads(call["function"]["arguments"])
                        x1 = arguments.get("x1", -1)
                        y1 = arguments.get("y1", -1)
                        x2 = arguments.get("x2", -1)
                        y2 = arguments.get("y2", -1)
                        
                        if x1 < 0 or y1 < 0 or x1 >= x2 or y1 >= y2:
                            print(f"❌ 坐标不合法：x1={x1}, y1={y1}, x2={x2}, y2={y2}")
                            continue
                        
                        pred_bbox = [x1, y1, x2, y2]
                        print(f"✅ 解析到Grounding坐标：{pred_bbox}")
                        return pred_bbox
                print("❌ 未找到gui_grounding工具调用结果")
                return None
            else:
                raw_content = assistant_msg.get("content", "")
                print("⚠️ 模型未调用工具")
                coords = re.findall(r"\[?(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\]?", raw_content)
                if coords:
                    pred_bbox = [int(c) for c in coords[0]]
                    print(f"✅ 正则提取坐标：{pred_bbox}")
                    return pred_bbox
                return None
        except Exception as e:
            print(f"❌ 解析响应失败：{str(e)}")
            return None

    def get_image_info(self, image):
        """获取图片的base64编码和尺寸信息"""
        if isinstance(image, str):
            image_path = image
            assert os.path.exists(image_path) and os.path.isfile(image_path), "Invalid input image path."
            return compress_image_and_to_base64(image_path)
        elif isinstance(image, Image.Image):
            width, height = image.size
            original_size = (width, height)
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=70)
            base64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
            return base64_str, original_size, original_size
        else:
            raise ValueError("Invalid image type. Must be str (path) or PIL.Image.")

    def ground_only_positive(self, instruction, image):
        if isinstance(image, str):
            image_path = image
            assert os.path.exists(image_path) and os.path.isfile(image_path), "Invalid input image path."
        
        print("=" * 50)
        print("测试配置：")
        print(f"API地址: {self.api_base}")
        print(f"API密钥: {self.api_key[:10]}..." if self.api_key else "API密钥: (未设置)")
        print(f"模型路径: {self.model_path}")
        print(f"测试指令: {instruction}")
        if isinstance(image, str):
            print(f"图片路径: {image}")
        print("=" * 50)

        print("\n📸 处理图片...")
        img_base64, original_size, compressed_size = self.get_image_info(image)
        if not img_base64:
            print("❌ 图片处理失败，终止调用")
            return {
                "result": "positive",
                "bbox": None,
                "point": None,
                "raw_response": ""
            }
        
        self.current_image_size = original_size

        print("\n🚀 发送GUI Grounding请求到Qwen3.5服务...")
        response_data = self.call_qwen_grounding_api(
            api_base=self.api_base,
            api_key=self.api_key,
            model_path=self.model_path,
            user_instruction=instruction,
            image_base64=img_base64,
            temperature=self.override_generation_config.get("temperature", 0.0),
            max_tokens=self.override_generation_config.get("max_tokens", 1024)
        )

        if not response_data:
            print("\n❌ 请求失败，请检查服务状态或配置")
            return {
                "result": "positive",
                "bbox": None,
                "point": None,
                "raw_response": str(response_data)
            }

        print("\n🔍 解析后的Grounding结果：")
        pred_bbox_pixel = self.parse_grounding_result(response_data)

        bbox = None
        click_point = None

        if pred_bbox_pixel and self.current_image_size:
            print(f"✅ 最终Grounding坐标（像素）：{pred_bbox_pixel}")
            print("  - 进行坐标归一化...")
            bbox = self.normalize_coordinates(pred_bbox_pixel, self.current_image_size)
            click_point = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
            print(f"✅ 最终点击点：{[f'{x:.4f}' for x in click_point]}")
        else:
            print("❌ 解析失败")
            print("\n📝 原始响应：")
            print(json.dumps(response_data, ensure_ascii=False, indent=2))

        result_dict = {
            "result": "positive",
            "bbox": bbox,
            "point": click_point,
            "raw_response": json.dumps(response_data, ensure_ascii=False)
        }

        print("\n🎉 测试完成！")
        return result_dict

    def ground_allow_negative(self, instruction, image=None):
        if isinstance(image, str):
            image_path = image
            assert os.path.exists(image_path) and os.path.isfile(image_path), "Invalid input image path."
        
        print("=" * 50)
        print("测试配置：")
        print(f"API地址: {self.api_base}")
        print(f"API密钥: {self.api_key[:10]}..." if self.api_key else "API密钥: (未设置)")
        print(f"模型路径: {self.model_path}")
        print(f"测试指令: {instruction}")
        if isinstance(image, str):
            print(f"图片路径: {image}")
        print("=" * 50)

        print("\n📸 处理图片...")
        img_base64, original_size, compressed_size = self.get_image_info(image)
        if not img_base64:
            print("❌ 图片处理失败，终止调用")
            return {
                "result": "failed",
                "bbox": None,
                "point": None,
                "raw_response": ""
            }
        
        self.current_image_size = original_size

        print("\n🚀 发送GUI Grounding请求到Qwen3.5服务...")
        response_data = self.call_qwen_grounding_api(
            api_base=self.api_base,
            api_key=self.api_key,
            model_path=self.model_path,
            user_instruction=instruction,
            image_base64=img_base64,
            temperature=self.override_generation_config.get("temperature", 0.0),
            max_tokens=self.override_generation_config.get("max_tokens", 1024)
        )

        if not response_data:
            print("\n❌ 请求失败，请检查服务状态或配置")
            return {
                "result": "failed",
                "bbox": None,
                "point": None,
                "raw_response": str(response_data)
            }

        if "negative" in str(response_data).lower() or "not found" in str(response_data).lower():
            print("\n✅ 识别为负样本")
            return {
                "result": "negative",
                "bbox": None,
                "point": None,
                "raw_response": json.dumps(response_data, ensure_ascii=False)
            }

        print("\n🔍 解析后的Grounding结果：")
        pred_bbox_pixel = self.parse_grounding_result(response_data)

        bbox = None
        click_point = None

        if pred_bbox_pixel and self.current_image_size:
            print(f"✅ 最终Grounding坐标（像素）：{pred_bbox_pixel}")
            print("  - 进行坐标归一化...")
            bbox = self.normalize_coordinates(pred_bbox_pixel, self.current_image_size)
            click_point = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
            print(f"✅ 最终点击点：{[f'{x:.4f}' for x in click_point]}")
        else:
            print("❌ 解析失败")
            print("\n📝 原始响应：")
            print(json.dumps(response_data, ensure_ascii=False, indent=2))

        result_dict = {
            "result": "positive" if (bbox or click_point) else "negative",
            "bbox": bbox,
            "point": click_point,
            "raw_response": json.dumps(response_data, ensure_ascii=False)
        }

        print("\n🎉 测试完成！")
        return result_dict
