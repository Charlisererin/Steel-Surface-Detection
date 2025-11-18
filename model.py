import torch
import torch.nn as nn

class self_net(nn.Module):
    def __init__(self, n_classes=4, n_channels=3,deep_supervision=False):
        super(self_net, self).__init__()  # 调用父类的构造函数
        self.n_classes = n_classes  # 存储输出类别数
        self.deep_supervision = deep_supervision  # 存储是否使用深层监督的标志
        self.filters = [4, 8, 16, 32, 64]  # 定义不同层的过滤器数量

        # 定义 U-Net++ 模块中的各个卷积层
        self.CONV3_1 = DynamicStackConv(64 * 2, 64, pre_Batch_Norm=True)

        self.CONV2_2 = DynamicStackConv(32 * 3, 32, pre_Batch_Norm=True)
        self.CONV2_1 = DynamicStackConv(32 * 2, 32, pre_Batch_Norm=True)

        self.CONV1_1 = DynamicStackConv(16 * 2, 16, pre_Batch_Norm=True)
        self.CONV1_2 = DynamicStackConv(16 * 3, 16, pre_Batch_Norm=True)
        self.CONV1_3 = DynamicStackConv(16 * 4, 16, pre_Batch_Norm=True)

        self.CONV0_1 = DynamicStackConv(8 * 2, 8, pre_Batch_Norm=True)
        self.CONV0_2 = DynamicStackConv(8 * 3, 8, pre_Batch_Norm=True)
        self.CONV0_3 = DynamicStackConv(8 * 4, 8, pre_Batch_Norm=True)
        self.CONV0_4 = DynamicStackConv(8 * 5, 8, pre_Batch_Norm=True)

        # 定义网络的每个阶段
        self.stage_0 = DynamicStackConv(3, 8, pre_Batch_Norm=False)  # 输入阶段
        self.stage_1 = DynamicStackConv(8, 16, pre_Batch_Norm=False)  # 第一阶段
        self.stage_2 = DynamicStackConv(16, 32, pre_Batch_Norm=False)  # 第二阶段
        self.stage_3 = DynamicStackConv(32, 64, pre_Batch_Norm=False)  # 第三阶段
        self.stage_4 = DynamicStackConv(64, 128, pre_Batch_Norm=False)  # 第四阶段

        self.pool = nn.MaxPool2d(2)  # 最大池化层，用于下采样

        # 定义上采样层
        self.upsample_3_1 = nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=4, stride=2, padding=1)

        self.upsample_2_1 = nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=4, stride=2, padding=1)
        self.upsample_2_2 = nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=4, stride=2, padding=1)

        self.upsample_1_1 = nn.ConvTranspose2d(in_channels=32, out_channels=16, kernel_size=4, stride=2, padding=1)
        self.upsample_1_2 = nn.ConvTranspose2d(in_channels=32, out_channels=16, kernel_size=4, stride=2, padding=1)
        self.upsample_1_3 = nn.ConvTranspose2d(in_channels=32, out_channels=16, kernel_size=4, stride=2, padding=1)

        self.upsample_0_1 = nn.ConvTranspose2d(in_channels=16, out_channels=8, kernel_size=4, stride=2, padding=1)
        self.upsample_0_2 = nn.ConvTranspose2d(in_channels=16, out_channels=8, kernel_size=4, stride=2, padding=1)
        self.upsample_0_3 = nn.ConvTranspose2d(in_channels=16, out_channels=8, kernel_size=4, stride=2, padding=1)
        self.upsample_0_4 = nn.ConvTranspose2d(in_channels=16, out_channels=8, kernel_size=4, stride=2, padding=1)

        # 定义分割头
        self.final_super_0_1 = nn.Sequential(
            nn.BatchNorm2d(8),  # BatchNorm
            nn.ReLU(),  # 激活函数
            nn.Conv2d(8, self.n_classes, 3, padding=1),  # 输出类别卷积
        )
        self.final_super_0_2 = nn.Sequential(
            nn.BatchNorm2d(8),  # BatchNorm
            nn.ReLU(),  # 激活函数
            nn.Conv2d(8, self.n_classes, 3, padding=1),  # 输出类别卷积
        )
        self.final_super_0_3 = nn.Sequential(
            nn.BatchNorm2d(8),  # BatchNorm
            nn.ReLU(),  # 激活函数
            nn.Conv2d(8, self.n_classes, 3, padding=1),  # 输出类别卷积
        )
        self.final_super_0_4 = nn.Sequential(
            nn.BatchNorm2d(8),  # BatchNorm
            nn.ReLU(),  # 激活函数
            nn.Conv2d(8, self.n_classes, 3, padding=1),  # 输出类别卷积
        )

    def forward(self, x):
        # 通过每个阶段进行下采样
        x_0_0 = self.stage_0(x)  # 输入阶段
        x_1_0 = self.stage_1(self.pool(x_0_0))  # 第一阶段
        x_2_0 = self.stage_2(self.pool(x_1_0))  # 第二阶段
        x_3_0 = self.stage_3(self.pool(x_2_0))  # 第三阶段
        x_4_0 = self.stage_4(self.pool(x_3_0))  # 第四阶段

        # 通过上采样和跳跃连接进行特征融合
        x_0_1 = torch.cat([self.upsample_0_1(x_1_0), x_0_0], 1)  # 上采样并连接
        x_0_1 = self.CONV0_1(x_0_1)  # 通过卷积模块

        x_1_1 = torch.cat([self.upsample_1_1(x_2_0), x_1_0], 1)  # 上采样并连接
        x_1_1 = self.CONV1_1(x_1_1)  # 通过卷积模块

        x_2_1 = torch.cat([self.upsample_2_1(x_3_0), x_2_0], 1)  # 上采样并连接
        x_2_1 = self.CONV2_1(x_2_1)  # 通过卷积模块

        x_3_1 = torch.cat([self.upsample_3_1(x_4_0), x_3_0], 1)  # 上采样并连接
        x_3_1 = self.CONV3_1(x_3_1)  # 通过卷积模块

        # 深层监督的多层次特征融合
        x_2_2 = torch.cat([self.upsample_2_2(x_3_1), x_2_0, x_2_1], 1)  # 上采样并连接
        x_2_2 = self.CONV2_2(x_2_2)  # 通过卷积模块

        x_1_2 = torch.cat([self.upsample_1_2(x_2_1), x_1_0, x_1_1], 1)  # 上采样并连接
        x_1_2 = self.CONV1_2(x_1_2)  # 通过卷积模块

        x_1_3 = torch.cat([self.upsample_1_3(x_2_2), x_1_0, x_1_1, x_1_2], 1)  # 上采样并连接
        x_1_3 = self.CONV1_3(x_1_3)  # 通过卷积模块

        x_0_2 = torch.cat([self.upsample_0_2(x_1_1), x_0_0, x_0_1], 1)  # 上采样并连接
        x_0_2 = self.CONV0_2(x_0_2)  # 通过卷积模块

        x_0_3 = torch.cat([self.upsample_0_3(x_1_2), x_0_0, x_0_1, x_0_2], 1)  # 上采样并连接
        x_0_3 = self.CONV0_3(x_0_3)  # 通过卷积模块

        x_0_4 = torch.cat([self.upsample_0_4(x_1_3), x_0_0, x_0_1, x_0_2, x_0_3], 1)  # 上采样并连接
        x_0_4 = self.CONV0_4(x_0_4)  # 通过卷积模块

        # 根据深层监督的设置返回输出
        if self.deep_supervision:
            out_put1 = self.final_super_0_1(x_0_1)  # 第一个监督输出
            out_put2 = self.final_super_0_2(x_0_2)  # 第二个监督输出
            out_put3 = self.final_super_0_3(x_0_3)  # 第三个监督输出
            out_put4 = self.final_super_0_4(x_0_4)  # 第四个监督输出
            return [out_put1, out_put2, out_put3, out_put4]  # 返回所有监督输出
        else:
            return self.final_super_0_4(x_0_4)  # 返回最终输出

class DynamicStackConv(nn.Module):
    def __init__(self, in_channels, out_channels, pre_Batch_Norm=True):
        super(DynamicStackConv, self).__init__()  # 调用父类的构造函数
        self.in_channels = in_channels  # 存储输入通道数
        self.out_channels = out_channels  # 存储输出通道数

        # 根据 pre_Batch_Norm 的值来构建卷积序列
        if pre_Batch_Norm:
            self.Conv_forward = nn.Sequential(
                nn.BatchNorm2d(self.in_channels),  # 在卷积前应用 BatchNorm
                nn.ReLU(),  # 激活函数
                nn.Conv2d(self.in_channels, self.out_channels, 3, padding=1),  # 卷积层
                nn.BatchNorm2d(out_channels),  # 在卷积后应用 BatchNorm
                nn.ReLU(),  # 激活函数
                nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1)  # 另一个卷积层
            )
        else:
            self.Conv_forward = nn.Sequential(
                nn.Conv2d(self.in_channels, self.out_channels, 3, padding=1),  # 卷积层
                nn.BatchNorm2d(out_channels),  # 在卷积后应用 BatchNorm
                nn.ReLU(),  # 激活函数
                nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1),  # 另一个卷积层
                nn.BatchNorm2d(self.out_channels),  # 在卷积后应用 BatchNorm
                nn.ReLU()  # 激活函数
            )

    def forward(self, x):
        x = self.Conv_forward(x)  # 通过卷积序列进行前向传播
        return x  # 返回输出特征图