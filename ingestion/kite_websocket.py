"""
crude_oil_intel/ingestion/kite_websocket.py
============================================
WebSocket client for Zerodha Kite to stream live MCX Crude Oil prices into TimescaleDB.
Runs as a standalone long-lived process.
"""

import logging
import os
import signal
import sys
import time
from datetime import datetime, timezone

from kiteconnect import KiteTicker

# Adjust python path if running standalone
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from storage.db import DatabaseWriter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("kite_websocket")

# MCX Crude Oil futures instrument token (You will need to fetch the active contract token dynamically in production)
# For demonstration, this is a placeholder instrument token.
MCX_CRUDE_TOKEN = 234567  

def main():
    api_key = os.environ.get("KITE_API_KEY")
    access_token = os.environ.get("KITE_ACCESS_TOKEN")
    db_dsn = os.environ.get("TIMESCALE_DSN", "postgresql://crude_admin:changeme123@timescaledb:5432/crude_intel")

    if not api_key or not access_token:
        logger.warning("KITE_API_KEY or KITE_ACCESS_TOKEN not set. Exiting Kite websocket client.")
        # We'll sleep and exit so the container doesn't restart-loop too aggressively
        time.sleep(10)
        sys.exit(1)

    db = DatabaseWriter(db_dsn)
    kws = KiteTicker(api_key, access_token)

    def on_ticks(ws, ticks):
        rows = []
        now_utc = datetime.now(timezone.utc).isoformat()
        
        for tick in ticks:
            if tick['instrument_token'] == MCX_CRUDE_TOKEN:
                ltp = tick.get('last_price')
                if ltp:
                    rows.append({
                        "ts_utc": now_utc,
                        "metric_name": "mcx_crude_ltp",
                        "value": ltp,
                        "unit": "INR/BBL"
                    })
        
        if rows:
            # Batch upsert to DB
            db.upsert_market_signals(rows, source="ZERODHA")

    def on_connect(ws, response):
        logger.info("Connected to Kite WebSocket. Subscribing to tokens: %s", [MCX_CRUDE_TOKEN])
        ws.subscribe([MCX_CRUDE_TOKEN])
        ws.set_mode(ws.MODE_LTP, [MCX_CRUDE_TOKEN])

    def on_close(ws, code, reason):
        logger.warning("WebSocket closed: %s - %s", code, reason)

    def on_error(ws, code, reason):
        logger.error("WebSocket error: %s - %s", code, reason)

    kws.on_ticks = on_ticks
    kws.on_connect = on_connect
    kws.on_close = on_close
    kws.on_error = on_error

    def shutdown_handler(signum, frame):
        logger.info("Received termination signal. Closing WebSocket...")
        if kws:
            kws.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    logger.info("Starting Kite WebSocket Client for MCX Crude...")
    
    # Blocks forever
    kws.connect(threaded=False)

if __name__ == "__main__":
    main()
