import requests

BASE_URL = "http://127.0.0.1:5724"


def test_health():
    r = requests.get(BASE_URL + "/health")
    print("health:", r.status_code, r.json())


def test_sentiment():
    sent_test_texts = [
        "公司预计今年净利润同比增长超过50%，并计划提高年度分红水平。",
        "受宏观经济影响，公司前三季度出现大额亏损，管理层下调了全年业绩指引。",
        "公司与全球知名科技企业签署长期战略合作协议，有望显著提升未来收入。",
        "由于核心产品销售不及预期，公司宣布裁员并关闭部分生产线。",
        "公司披露重大诉讼事项，如败诉将对公司财务状况产生重大不利影响。",
        "公司成功完成新一轮融资，引入多家知名机构投资者。",
    ]
    print("\n=== Sentiment Tests ===")
    for text in sent_test_texts:
        r = requests.post(BASE_URL + "/predict_sentiment", json={"text": text})
        print(f"text: {text}")
        print(" ->", r.status_code, r.json())


def test_topic():
    topic_test_texts = [
        "国泰君安证券股份有限公司关于XX股份有限公司首次公开发行股票并上市之保荐书",
        "中信证券股份有限公司关于XX股份有限公司2024年度现场检查报告之核查意见",
        "XX股份有限公司公司章程（2024年5月修订）",
        "XX股份有限公司关于修改〈公司章程〉部分条款的公告",
        "XX股份有限公司关于与控股股东发生关联交易的公告",
        "XX股份有限公司2024年年度股东大会利润分配方案决议公告",
        "XX股份有限公司2023年度权益分派实施公告",
        "XX股份有限公司关于2024年度利润分配预案的公告",
        "XX股份有限公司2024年半年度报告全文",
        "招商证券股份有限公司关于XX股份有限公司非公开发行A股股票之发行保荐书",
        "XX股份有限公司2023年年度报告全文",
        "XX股份有限公司2023年年度报告摘要",
        "XX股份有限公司独立董事候选人声明",
        "XX股份有限公司独立董事提名人声明",
        "XX股份有限公司2023年度独立董事述职报告",
        "XX股份有限公司2024年第二次临时股东大会决议公告",
        "XX股份有限公司关于涉及诉讼仲裁事项的公告",
        "XX股份有限公司关于公司高级管理人员变更的公告",
    ]
    print("\n=== Topic Tests ===")
    for text in topic_test_texts:
        r = requests.post(BASE_URL + "/predict_topic", json={"text": text})
        print(f"text: {text}")
        print(" ->", r.status_code, r.json())


if __name__ == "__main__":
    test_health()
    test_sentiment()
    test_topic()
