本项目完成了两个子任务
1.依据新闻标题进行情感分类
2.将新闻进行分类，分成18个类目

LR模型和gte模型未上传，通过执行data_mining_task2.py来获得，模型自动保存在文件夹中
本项目已经挂载在docker和阿里云容器中

拉取远程镜像：
docker pull crpi-j497y7jtqhebnsmy.cn-shenzhen.personal.cr.aliyuncs.com/data_mining_task2/mds5020-task2:latest

运行容器：
docker run -p 5724:5724 --name mds5020-task2-test crpi-j497y7jtqhebnsmy.cn-shenzhen.personal.cr.aliyuncs.com/data_mining_task2/mds5020-task2:latest

可以直接测试
