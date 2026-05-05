import tkinter as tk
from tkinter import filedialog, ttk
from ultralytics import YOLO
from PIL import Image, ImageTk
import time


class ObjectDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("学生行为检测")
        self.root.geometry("1000x900")
        self.model = YOLO('runs/train/exp3/weights/best.pt')
        self.current_results = None
        self.setup_ui()

    def setup_ui(self):
        # 按钮
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=10)

        self.btn_load = tk.Button(btn_frame, text="加载图片", command=self.load_image,
                                  font=("Arial", 12), bg="#4CAF50", fg="white",
                                  padx=20, pady=5)
        self.btn_load.pack()

        # 图片显示区域
        img_frame = tk.LabelFrame(self.root, text="检测结果", font=("Arial", 10, "bold"))
        img_frame.pack(pady=10, padx=10, fill="both", expand=True)

        self.lbl_image = tk.Label(img_frame)
        self.lbl_image.pack()

        # 参数显示区域
        params_frame = tk.LabelFrame(self.root, text="检测参数", font=("Arial", 10, "bold"))
        params_frame.pack(pady=10, padx=10, fill="x")

        # 使用网格布局显示参数
        self.lbl_inference_time = tk.Label(params_frame, text="推理速度: --",
                                           font=("Arial", 10), anchor="w")
        self.lbl_inference_time.grid(row=0, column=0, sticky="w", padx=10, pady=5)

        self.lbl_preprocess_time = tk.Label(params_frame, text="预处理时间: --",
                                            font=("Arial", 10), anchor="w")
        self.lbl_preprocess_time.grid(row=0, column=1, sticky="w", padx=10, pady=5)

        self.lbl_postprocess_time = tk.Label(params_frame, text="后处理时间: --",
                                             font=("Arial", 10), anchor="w")
        self.lbl_postprocess_time.grid(row=1, column=0, sticky="w", padx=10, pady=5)

        self.lbl_objects_count = tk.Label(params_frame, text="检测对象数: --",
                                          font=("Arial", 10), anchor="w")
        self.lbl_objects_count.grid(row=1, column=1, sticky="w", padx=10, pady=5)

        self.lbl_avg_conf = tk.Label(params_frame, text="平均置信度: --",
                                     font=("Arial", 10), anchor="w")
        self.lbl_avg_conf.grid(row=2, column=0, sticky="w", padx=10, pady=5)

        self.lbl_avg_size = tk.Label(params_frame, text="平均大小: --",
                                     font=("Arial", 10), anchor="w")
        self.lbl_avg_size.grid(row=2, column=1, sticky="w", padx=10, pady=5)

        self.lbl_density = tk.Label(params_frame, text="纹饰密度: --",
                                    font=("Arial", 10), anchor="w")
        self.lbl_density.grid(row=3, column=0, sticky="w", padx=10, pady=5)

        self.lbl_class_dist = tk.Label(params_frame, text="类别分布: --",
                                       font=("Arial", 10), anchor="w")
        self.lbl_class_dist.grid(row=3, column=1, sticky="w", padx=10, pady=5)

        # 详细信息显示区域
        details_frame = tk.LabelFrame(self.root, text="检测详情", font=("Arial", 10, "bold"))
        details_frame.pack(pady=10, padx=10, fill="both", expand=False)

        # 创建表格显示检测到的对象
        columns = ("类别", "置信度", "位置(x1, y1, x2, y2)")
        self.tree = ttk.Treeview(details_frame, columns=columns, show="headings", height=6)

        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=150, anchor="center")

        self.tree.pack(fill="both", expand=True, padx=5, pady=5)

        # 添加滚动条
        scrollbar = ttk.Scrollbar(details_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")

    def load_image(self):
        file_path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")]
        )
        if file_path:
            # 开始时间
            start_time = time.time()

            # 执行推理
            results = self.model(file_path)
            self.current_results = results[0]

            # 计算总时间
            total_time = time.time() - start_time

            # 显示结果图片
            self.display_result_image()

            # 更新参数显示
            self.update_parameters(total_time)

            # 更新详细信息
            self.update_details()

    def display_result_image(self):
        """显示检测结果图片"""
        # 绘制检测结果
        result_img = self.current_results.plot()

        # 转换为PIL图片
        result_img = Image.fromarray(result_img[..., ::-1])  # BGR to RGB

        # 调整图片大小以适应窗口
        max_width, max_height = 700, 400
        result_img.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)

        # 转换为Tkinter可用格式
        photo = ImageTk.PhotoImage(result_img)

        # 更新标签
        self.lbl_image.config(image=photo)
        self.lbl_image.image = photo  # 保持引用

    def update_parameters(self, total_time):
        """更新参数显示"""
        result = self.current_results

        # 获取速度信息（毫秒）
        speed = result.speed
        preprocess_time = speed.get('preprocess', 0)
        inference_time = speed.get('inference', 0)
        postprocess_time = speed.get('postprocess', 0)

        # 获取检测到的对象数量
        num_objects = len(result.boxes) if result.boxes is not None else 0

        # 1. 计算平均置信度
        avg_conf = 0
        if num_objects > 0:
            avg_conf = result.boxes.conf.mean().item()

        # 2. 计算平均目标大小 (面积)
        avg_size = 0
        if num_objects > 0:
            widths = result.boxes.xywh[:, 2]
            heights = result.boxes.xywh[:, 3]
            avg_size = (widths * heights).mean().item()

        # 3. 计算纹饰密度 (每百万像素中的目标数量)
        density = 0
        img_h, img_w = result.orig_shape
        total_pixels = img_h * img_w
        if total_pixels > 0:
            density = (num_objects / total_pixels) * 1000000

        # 4. 类别分布
        class_dist_str = "--"
        if num_objects > 0:
            counts = {}
            for cls_id in result.boxes.cls:
                name = result.names[int(cls_id.item())]
                counts[name] = counts.get(name, 0) + 1
            class_dist_str = ", ".join([f"{k}:{v}" for k, v in counts.items()])

        # 更新标签
        self.lbl_preprocess_time.config(
            text=f"预处理时间: {preprocess_time:.2f} ms"
        )
        self.lbl_inference_time.config(
            text=f"推理速度: {inference_time:.2f} ms"
        )
        self.lbl_postprocess_time.config(
            text=f"后处理时间: {postprocess_time:.2f} ms"
        )
        self.lbl_objects_count.config(
            text=f"检测对象数: {num_objects}"
        )
        self.lbl_avg_conf.config(
            text=f"平均置信度: {avg_conf:.2%}"
        )
        self.lbl_avg_size.config(
            text=f"平均大小: {avg_size:.0f} px²"
        )
        self.lbl_density.config(
            text=f"纹饰密度: {density:.2f} (个/MP)"
        )
        self.lbl_class_dist.config(
            text=f"类别分布: {class_dist_str}"
        )

    def update_details(self):
        # 清空现有内容
        for item in self.tree.get_children():
            self.tree.delete(item)

        # 添加新数据
        if self.current_results.boxes is not None:
            boxes = self.current_results.boxes
            for i, box in enumerate(boxes):
                # 获取类别名称
                cls_id = int(box.cls[0])
                cls_name = self.current_results.names[cls_id]

                # 获取置信度
                conf = float(box.conf[0])

                # 获取坐标
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                position = f"({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})"

                # 插入到表格
                self.tree.insert("", "end", values=(
                    cls_name,
                    f"{conf:.2%}",
                    position
                ))


if __name__ == "__main__":
    root = tk.Tk()
    app = ObjectDetectorApp(root)
    root.mainloop()


