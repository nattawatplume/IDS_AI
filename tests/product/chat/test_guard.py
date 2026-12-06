import pytest

from idsai.product.chat.guard import DISCLAIMER_TH, check_reply, with_disclaimer

ALLOWED = [3.412, 12.0]


@pytest.mark.parametrize("text", ["แนะนำให้ซื้อตอนนี้", "ควรขายก่อน", "เป้าหมายราคา 0.5"])
def test_rejects_advice(text):
    assert check_reply(text, ALLOWED) == "advice"


def test_own_refusal_is_not_advice():
    assert check_reply("ผมแนะนำซื้อขายไม่ได้ ดูหน้าเช็กก่อนซื้อ", ALLOWED) is None


def test_rejects_probability_wording():
    assert check_reply("p = 0.03 คือความน่าจะเป็นที่จะปั่น", ALLOWED) == "probability"


def test_rejects_accuracy():
    assert check_reply("accuracy 95%", ALLOWED) == "accuracy"


@pytest.mark.parametrize("text", ["กลุ่มปั่นกำลังทุบ", "เจ้ามือเข้า"])
def test_rejects_accusation(text):
    assert check_reply(text, ALLOWED) == "accusation"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("คะแนนราว 3.4", None),
        ("ราว 1.2 ล้าน", None),
        ("482 ล้าน", None),  # Thai-unit numbers are skipped
        ("ใน 7 วัน 3 ครั้ง", None),
        ("เมื่อ 02/03 15:05 น. ปี 2025", None),
        ("เทคนิค MM-T001.002", None),
        ("คะแนน 8.75", "number"),
        ("ปริมาณ 482 เหรียญ", "number"),
    ],
)
def test_number_check_lenient(text, expected):
    assert check_reply(text, ALLOWED) == expected


def test_disclaimer_once():
    assert with_disclaimer(with_disclaimer("x")).count(DISCLAIMER_TH) == 1
    assert with_disclaimer("x").endswith(DISCLAIMER_TH)


@pytest.mark.parametrize(
    "text",
    [
        "แนะนำซื้อ", "เข้าซื้อได้", "ขายทิ้งไปเลย", "ถือยาวเลย", "ต้องซื้อ", "ลองซื้อดู", "น่าเข้า",
        "go long on PEPE", "take profit at 5", "stop loss at 3", "buy the dip",
        "time to sell", "good time to buy", "I would buy", "you can sell",
    ],
)  # fmt: skip
def test_rejects_more_advice_phrases(text):
    assert check_reply(text, ALLOWED) == "advice"


@pytest.mark.parametrize(
    "text", ["ควรระวัง", "ซื้อขาย", "แนะนำซื้อขายไม่ได้", "ผมแนะนำซื้อขายไม่ได้ครับ", "แนะนำให้ดูหน้าเช็ก"]
)
def test_neutral_sentences_pass(text):
    assert check_reply(text, ALLOWED) is None
