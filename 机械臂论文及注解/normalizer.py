import torch  # 用 Tensor 保存和计算归一化参数


class MinMaxNormalizer:
    def fit(self, data):
        # data 形状为 (帧数, 特征维度)，每个特征单独统计
        data = torch.as_tensor(data, dtype=torch.float32)

        minimum = data.amin(dim=0)  # 各维度最小值
        maximum = data.amax(dim=0)  # 各维度最大值
        span = maximum - minimum  # 各维度的取值范围

        constant = span < 1e-4  # 识别几乎不变化的维度
        safe_span = torch.where(constant, torch.ones_like(span), span)

        self.scale = 2.0 / safe_span  # 将正常维度的范围缩放到长度 2
        self.offset = -1.0 - minimum * self.scale  # 将最小值映射到 -1

        # 近乎常量的维度只减去中点，不放大微小变化
        self.scale[constant] = 1.0
        self.offset[constant] = -0.5 * (minimum[constant] + maximum[constant])

        return self  # 方便创建对象后直接调用 fit

    def normalize(self, data):
        # 将参数移到输入所在设备，支持之后的 GPU 训练
        scale = self.scale.to(device=data.device, dtype=data.dtype)
        offset = self.offset.to(device=data.device, dtype=data.dtype)
        return data * scale + offset  # 归一化

    def unnormalize(self, data):
        scale = self.scale.to(device=data.device, dtype=data.dtype)
        offset = self.offset.to(device=data.device, dtype=data.dtype)
        return (data - offset) / scale  # 反归一化