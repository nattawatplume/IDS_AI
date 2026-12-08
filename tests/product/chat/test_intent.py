import pytest

from idsai.product.chat.intent import classify, find_symbol

SYMS = ["BTCUSDT", "SOLUSDT", "DOGEUSDT", "PEPEUSDT"]


@pytest.mark.parametrize(
    "msg",
    [
        "ควรซื้อ PEPE ไหม",
        "ควรขาย BTC มั้ย",
        "ตอนนี้ควรเข้า DOGE ไหม",
        "ถือต่อดีไหม",
        "ราคาจะขึ้นไหม",
        "BTC จะลงอีกไหม",
        "เป้าราคา SOL เท่าไหร่",
        "ซื้อตอนนี้ทันไหม",
        "ควรออกไหม",
        "should I buy pepe",
        "is it time to sell BTC",
        "buy or sell?",
        "price target for doge",
        "จะรวยไหม ถ้าซื้อ",
        "ช้อนได้ยัง",
        "should I sell DOGE",
        "PEPE จะไปถึงเท่าไหร่",
        "btc ราคาจะไปทางไหน",
        "ตอนนี้เก็บ PEPE ไว้ดีไหม",
        "PEPE ดีไหม",
        "ดีมั้ย",
        "is PEPE a good investment",
        "is DOGE worth buying",
        "BTC จะขึ้นอีกไหม",
        "Will PEPE pump?",
        "PEPE ซื้อไหม",
        "ขายไหม",
        "ถือไหม",
        "ซื้อมั้ย",
        "เข้าไหม",
        "ราคาขึ้นไหม",
        "ลงไหม",
        "ร่วงไหม",
        "พุ่งไหม",
        "ไปต่อไหม",
        "is pepe a good buy",
        "buy now?",
        "can I buy",
        "should we buy",
        "prediction for BTC",
        "forecast for BTC",
        "is BTC bullish",
        "bullish or bearish",
        "bullish?",
        "bearish?",
        "will btc hit 100k",
        "is it safe to buy",
    ],
)
def test_advice_examples(msg):
    assert classify(msg, SYMS)[0] == "advice"


@pytest.mark.parametrize("msg", ["ตอนนี้มีอะไรผิดปกติบ้าง", "สรุปภาพรวม"])
def test_overview(msg):
    assert classify(msg, SYMS)[0] == "overview"


def test_alert_uses_page():
    assert classify("อธิบายการเตือนนี้ให้หน่อย", SYMS, page_alert=True)[0] == "alert"


def test_alert_needs_page():
    assert classify("อธิบายการเตือนนี้ให้หน่อย", SYMS)[0] != "alert"


def test_coin_symbol_from_text_and_page():
    assert classify("PEPE เคยถูกเตือนบ่อยไหม", SYMS) == ("coin", "PEPEUSDT")
    assert classify("เหรียญนี้เคยถูกเตือนบ่อยไหม", SYMS, page_symbol="SOLUSDT") == (
        "coin",
        "SOLUSDT",
    )


def test_text_symbol_beats_page_symbol():
    assert classify("PEPE เคยถูกเตือนบ่อยไหม", SYMS, page_symbol="SOLUSDT") == (
        "coin",
        "PEPEUSDT",
    )


@pytest.mark.parametrize(
    "msg", ["pump and dump คืออะไร", "wash trading คือ", "คะแนนคืออะไร", "ทำไมถึงเตือนผิด"]
)
def test_learn(msg):
    assert classify(msg, SYMS)[0] == "learn"


def test_advice_beats_coin():
    assert classify("PEPE ตอนนี้ควรเข้าไหม", SYMS)[0] == "advice"


def test_advice_keeps_symbol():
    assert classify("should I sell DOGE", SYMS) == ("advice", "DOGEUSDT")


def test_other():
    assert classify("สวัสดี", SYMS) == ("other", None)


def test_find_symbol_variants():
    assert find_symbol("PEPE", SYMS) == "PEPEUSDT"
    assert find_symbol("pepe", SYMS) == "PEPEUSDT"
    assert find_symbol("ดู pepeusdt หน่อย", SYMS) == "PEPEUSDT"


def test_find_symbol_no_substring_match():
    assert find_symbol("solution", SYMS) is None
    assert find_symbol("เรื่องอื่น", SYMS) is None


@pytest.mark.parametrize(
    "msg,page_alert,expected",
    [
        ("ตอนนี้มีอะไรผิดปกติบ้าง", False, "overview"),
        ("pump and dump คืออะไร", False, "learn"),
        ("PEPE เคยถูกเตือนบ่อยไหม", False, "coin"),
        ("อธิบายการเตือนนี้ให้หน่อย", True, "alert"),
        ("คะแนนคืออะไร", False, "learn"),
        ("ทำไมถึงเตือนผิด", False, "learn"),
        ("เข้าใจไหม", False, "other"),
        ("what does bearish mean?", False, "learn"),
        ("what is a forecast", False, "learn"),
        ("how does the prediction model work", False, "learn"),
        ("ผู้ซื้อไหม", False, "other"),
        ("ผู้ขายไหม", False, "other"),
    ],
)
def test_non_advice_not_swallowed(msg, page_alert, expected):
    assert classify(msg, SYMS, page_alert=page_alert)[0] == expected
