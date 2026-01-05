# indicators/ict_smc.py

def detect_structure(df):
    """BOS (Market Kırılımı) kontrolü"""
    last_close = df['close'].iloc[-1]
    prev_high = df['high'].iloc[-15:-1].max()
    prev_low = df['low'].iloc[-15:-1].min()
    
    if last_close > prev_high: return "BULLISH_BOS"
    if last_close < prev_low: return "BEARISH_BOS"
    return "NEUTRAL"

def detect_fvg(df):
    """FVG (Fiyat Boşluğu) kontrolü"""
    # Son 3 mum (gap tespiti)
    if df['high'].iloc[-3] < df['low'].iloc[-1]: return "BULL_GAP"
    if df['low'].iloc[-3] > df['high'].iloc[-1]: return "BEAR_GAP"
    return None

