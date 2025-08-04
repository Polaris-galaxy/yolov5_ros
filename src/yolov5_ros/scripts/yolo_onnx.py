#!/usr/bin/env python
# -*- coding: utf-8 -*-

import cv2
import numpy as np
import rospy
import onnxruntime as ort
from std_msgs.msg import Header
from sensor_msgs.msg import Image
from yolov5_ros_msgs.msg import BoundingBox, BoundingBoxes

class Yolo_Dect:
    def __init__(self):
        # 初始化模型参数
        self.img_size = 640 
        self.conf_threshold = rospy.get_param('~conf', 0.5)
        self.iou_threshold = 0.5
        
        # 加载ONNX模型
        onnx_path = rospy.get_param('~onnx_path', 'best.onnx')
        self.session = ort.InferenceSession(
            onnx_path,
            providers=['CUDAExecutionProvider' if ort.get_device() == 'GPU' else 'CPUExecutionProvider']
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]

        # 初始化ROS组件
        image_topic = rospy.get_param('~image_topic', '/camera/color/image_raw')
        self.class_names = rospy.get_param('~class_names', 'yangmao') 
        
        # 图像订阅者（增大缓冲区防止丢帧）
        self.color_sub = rospy.Subscriber(
            image_topic,
            Image,
            self.image_callback,
            queue_size=1,
            buff_size=2**24 
        )
        
        # 初始化发布者
        self.position_pub = rospy.Publisher('/yolov5/BoundingBoxes', BoundingBoxes, queue_size=10)
        self.image_pub = rospy.Publisher('/yolov5/detection_image', Image, queue_size=10)

        # 颜色缓存字典
        self.classes_colors = {}
        
        rospy.loginfo("YOLOv5 ONNX节点初始化完成，等待图像输入...")

    def preprocess(self, img):
        """图像预处理流程"""
        try:
            # 保持原始颜色空间（假设摄像头直接输出BGR格式）
            resized = cv2.resize(img, (self.img_size, self.img_size))
            normalized = resized.astype(np.float32) / 255.0
            return np.transpose(normalized, (2, 0, 1))[np.newaxis, ...] 
        except Exception as e:
            rospy.logerr(f"预处理失败: {str(e)}")
            return None

    def parse_detections(self, outputs, orig_shape):
        """解析模型输出到检测结果"""
        try:
            preds = outputs[0][0]
            
            boxes = []
            scores = []
            class_ids = []
            
            for det in preds:
                x_center, y_center, w, h, conf, cls_id = det[:6]
                if conf < self.conf_threshold:
                    continue
                
                # 转换到原始图像坐标
                x_center *= orig_shape[1] / self.img_size 
                y_center *= orig_shape[0] / self.img_size 
                w *= orig_shape[1] / self.img_size
                h *= orig_shape[0] / self.img_size
                
                x1 = int(x_center - w/2)
                y1 = int(y_center - h/2)
                x2 = int(x_center + w/2)
                y2 = int(y_center + h/2)
                
                boxes.append([x1, y1, x2, y2])
                scores.append(float(conf))
                class_ids.append(int(cls_id))
            
            return np.array(boxes), np.array(scores), np.array(class_ids)
        except Exception as e:
            rospy.logerr(f"解析检测结果失败: {str(e)}")
            return [], [], []

    def image_callback(self, msg):
        """图像回调处理核心逻辑"""
        try:
            # 转换ROS Image到OpenCV格式
            cv_image = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
            cv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGB2BGR)
            
            # 执行预处理
            input_tensor = self.preprocess(cv_image)
            if input_tensor is None:
                return
                
            # ONNX推理
            outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
            
            # 解析检测结果
            boxes, scores, class_ids = self.parse_detections(outputs, cv_image.shape)
            
            # 执行NMS
            if len(boxes) > 0:
                indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 
                                         self.conf_threshold, self.iou_threshold)
                indices = indices.flatten()
                boxes = boxes[indices]
                scores = scores[indices]
                class_ids = class_ids[indices]
            
            # 准备发布消息
            bbox_msg = BoundingBoxes()
            bbox_msg.header = msg.header
            bbox_msg.image_header = msg.header
            
            # 可视化处理
            vis_image = cv_image.copy()
            for box, score, cls_id in zip(boxes, scores, class_ids):
                # 创建边界框消息
                bbox = BoundingBox()
                bbox.xmin = int(box[0])
                bbox.ymin = int(box[1])
                bbox.xmax = int(box[2])
                bbox.ymax = int(box[3])
                bbox.Class = self.class_names[cls_id]
                bbox.probability = float(score)
                bbox_msg.bounding_boxes.append(bbox)
                
                # 绘制检测框
                color = self.classes_colors.get(bbox.Class, 
                    np.random.randint(0, 255, 3).tolist())
                self.classes_colors[bbox.Class] = color
                
                cv2.rectangle(vis_image, (bbox.xmin, bbox.ymin), 
                            (bbox.xmax, bbox.ymax), color, 2)
                cv2.putText(vis_image,
                           f"{bbox.Class}: {score:.2f}",
                           (bbox.xmin, max(20, bbox.ymin-5)),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                           (255,255,255), 2)
            
            # 发布消息
            self.position_pub.publish(bbox_msg)
            self.publish_visualization(vis_image, msg.height, msg.width)
            
        except Exception as e:
            rospy.logerr(f"图像处理异常: {str(e)}")

    def publish_visualization(self, cv_image, height, width):
        """发布可视化图像到ROS话题"""
        try:
            rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            img_msg = Image()
            img_msg.header.stamp = rospy.Time.now()
            img_msg.height = height
            img_msg.width = width
            img_msg.encoding = "rgb8"
            img_msg.data = rgb_image.tobytes()
            img_msg.step = width * 3
            self.image_pub.publish(img_msg)
        except Exception as e:
            rospy.logerr(f"可视化发布失败: {str(e)}")

if __name__ == "__main__":
    rospy.init_node('yolov5_ros_onnx')
    detector = Yolo_Dect()
    rospy.spin()