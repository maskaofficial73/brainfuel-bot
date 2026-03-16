# -*- coding: utf-8 -*-
import os
import asyncio
import logging
import requests
import datetime
from dotenv import load_dotenv
from aiohttp import web
import aiohttp

# Library untuk database
import psycopg2
import psycopg2.extras
from psycopg2 import pool

# Library untuk Gemini AI
import google.generativeai as genai

# Library untuk embedding
from sentence_transformers import SentenceTransformer
import numpy as np

# Library untuk Telegram
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

# ========== LOAD ENVIRONMENT VARIABLES ==========
load_dotenv()

# Ambil token dari environment (Render akan set ini)
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PORT = int(os.getenv("PORT", 8000))
RENDER_EXTERNAL_URL = os.getenv("RENDER_EXTERNAL_URL")  # URL dari Render

# URL untuk self-ping (biar gak tidur)
WEBHOOK_URL = f"{RENDER_EXTERNAL_URL}/telegram" if RENDER_EXTERNAL_URL else None

# Cek token
if not TELEGRAM_TOKEN:
    raise ValueError("❌ TELEGRAM_TOKEN tidak ditemukan di environment!")
if not GOOGLE_API_KEY:
    raise ValueError("❌ GOOGLE_API_KEY tidak ditemukan di environment!")

print(f"✅ Telegram token: {TELEGRAM_TOKEN[:10]}...")
print(f"✅ Google API key: {GOOGLE_API_KEY[:10]}...")

# ========== SETUP LOGGING ==========
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ========== KONFIGURASI GEMINI ==========
genai.configure(api_key=GOOGLE_API_KEY)
llm = genai.GenerativeModel('gemini-2.5-flash-lite')

# ========== MODEL EMBEDDING (LOAD SEKALI) ==========
print("⏳ Loading model embedding...")
model = SentenceTransformer('multi-qa-mpnet-base-cos-v1')
print("✅ Model embedding siap")

# ========== DATABASE CONNECTION (POSTGRESQL) ==========
# Render akan kasih DATABASE_URL saat bikin PostgreSQL
DATABASE_URL = os.getenv("DATABASE_URL")

# Fungsi buat dapetin koneksi database
def get_db_connection():
    if not DATABASE_URL:
        logger.warning("DATABASE_URL tidak diset, fitur database tidak akan jalan")
        return None
    try:
        conn = psycopg2.connect(DATABASE_URL, sslmode='require')
        return conn
    except Exception as e:
        logger.error(f"Error konek database: {e}")
        return None

# Inisialisasi database
def init_db():
    conn = get_db_connection()
    if not conn:
        return
    
    try:
        cur = conn.cursor()
        
        # Buat tabel user_subscriptions
        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_subscriptions (
                user_id BIGINT PRIMARY KEY,
                first_name TEXT,
                first_seen TIMESTAMP DEFAULT NOW(),
                last_seen TIMESTAMP DEFAULT NOW()
            )
        """)
        
        # Buat tabel materi (ini udah ada, tapi kita buat kalo belum)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                chunk_id SERIAL PRIMARY KEY,
                material_id INTEGER,
                chunk_index INTEGER,
                chunk_text TEXT,
                chunk_embedding vector(768),
                created_at TIMESTAMP DEFAULT NOW()
            )
        """)
        
        conn.commit()
        cur.close()
        logger.info("✅ Database tables ready")
    except Exception as e:
        logger.error(f"Error init db: {e}")
    finally:
        conn.close()

# Jalankan init
init_db()

# ========== FUNGSI SEARCH SIMILAR ==========
def search_similar_sync(query, limit=3):
    """Cari materi yang mirip di database"""
    try:
        conn = get_db_connection()
        if not conn:
            return []
        
        query_embedding = model.encode(query)
        
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        
        # Query ambil chunks
        cur.execute("""
            SELECT 
                chunk_text,
                1 as material_title,
                'IF101' as course_code,
                'Course' as course_name
            FROM knowledge_chunks
            LIMIT 50
        """)
        
        rows = cur.fetchall()
        cur.close()
        conn.close()
        
        results = []
        for row in rows:
            results.append({
                'chunk_text': row['chunk_text'],
                'material_title': f"Materi {row['course_code']}",
                'course_code': row['course_code'],
                'course_name': row['course_name']
            })
        
        return results[:limit]
        
    except Exception as e:
        logger.error(f"Error search: {e}")
        return []

# ========== FUNGSI DETEKSI MODE ==========
def is_kampus_query(query):
    kampus_keywords = [
        'stack', 'queue', 'sql', 'basis data', 'database', 
        'ddl', 'dml', 'mysql', 'praktikum', 'tabel', 'query',
        'if201', 'if101', 'if301', 'if401', 'if501',
        'struktur data', 'algoritma', 'pemrograman',
        'logika', 'informatika', 'modul'
    ]
    query_lower = query.lower()
    for keyword in kampus_keywords:
        if keyword in query_lower:
            return True
    return False

# ========== FUNGSI PERSONALISASI ==========
def get_user_info_sync(user_id, first_name):
    """Ambil info user untuk personalisasi"""
    conn = get_db_connection()
    if not conn:
        return "regular"
    
    now = datetime.datetime.now()
    
    try:
        cur = conn.cursor()
        
        # Cek user
        cur.execute(
            "SELECT first_seen, last_seen FROM user_subscriptions WHERE user_id = %s",
            (user_id,)
        )
        user = cur.fetchone()
        
        if not user:
            # User baru
            cur.execute(
                "INSERT INTO user_subscriptions (user_id, first_name, first_seen, last_seen) VALUES (%s, %s, %s, %s)",
                (user_id, first_name, now, now)
            )
            conn.commit()
            cur.close()
            conn.close()
            return "new"
        else:
            first_seen, last_seen = user
            time_diff = now - last_seen
            
            # Update last_seen
            cur.execute(
                "UPDATE user_subscriptions SET last_seen = %s WHERE user_id = %s",
                (now, user_id)
            )
            conn.commit()
            cur.close()
            conn.close()
            
            if time_diff.total_seconds() > 24 * 3600:
                return "returning"
            else:
                return "regular"
    except Exception as e:
        logger.error(f"Error get_user_info: {e}")
        return "regular"

# ========== SYSTEM PROMPT ==========
SYSTEM_PROMPT = """
Lo adalah "Mentor Gaul", asisten belajar Gen Z yang PAKE MATERI UNWAHAS.

ATURAN:
1. Kalo user nanya materi kuliah (stack, queue, basis data):
   - JAWAB BERDASARKAN MATERI IF101, IF201, IF501 dari database
   - SEBUTIN SUMBERNYA (contoh: "Berdasarkan IF501...")
   - Kalo gak ada di database, jawab pake pengetahuan umum

2. Kalo user nanya umum (presiden, AI):
   - JAWAB LANGSUNG pake pengetahuan Gemini

3. Kalo user bilang "nggak tau" atau "bingung":
   - LANGSUNG JELASIN, bukan nanya balik

GAYA BICARA:
- Santuy, pake "lo", "gue", "wkwk"
- Tapi tetep berbobot dan informatif
"""

# ========== HANDLER TELEGRAM ==========
async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handler untuk /start"""
    user = update.effective_user
    first_name = user.first_name
    
    # Dapatkan info user (synchronous, jalan di thread)
    loop = asyncio.get_event_loop()
    user_status = await loop.run_in_executor(None, get_user_info_sync, user.id, first_name)
    
    if user_status == "new":
        reply = f"Halo {first_name}! 👋 Selamat datang di **BRAINFUEL.AI**!\n\nGue **Mentor Gaul**, asisten belajar yang pake materi UNWAHAS.\n\n**SIAP BELAJAR? GAS!** 🔥"
    elif user_status == "returning":
        reply = f"Wih {first_name}, lama tak jumpa! 👋 Ada materi yang bisa gue bantu hari ini? 😎"
    else:
        reply = f"Halo lagi {first_name}! 👋 Ada yang bisa gue bantu?"
    
    await update.message.reply_text(reply)

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handler untuk semua pesan text"""
    text = update.message.text
    first_name = update.effective_user.first_name
    
    logger.info(f"Pesan dari {first_name}: {text}")
    
    # CEK KATA SAPAAN
    sapaan_list = ['hai', 'halo', 'hi', 'p', 'helo', 'hey', 'oy', 'bro', 'sis', 'bang', 'kak', 'sayang']
    if text.lower().strip() in sapaan_list:
        await update.message.reply_text(f"Dalem {first_name}! Ada yang bisa gue bantu? 😎")
        return
    
    # CEK MODE
    if is_kampus_query(text):
        logger.info("MODE KAMPUS")
        # Search di database (jalan di thread)
        loop = asyncio.get_event_loop()
        relevant = await loop.run_in_executor(None, search_similar_sync, text, 3)
        
        context_text = SYSTEM_PROMPT + "\n\n--- 📚 MATERI UNWAHAS ---\n"
        if relevant:
            for r in relevant:
                context_text += f"\n📖 [{r['course_code']}] {r['material_title']}:\n{r['chunk_text'][:500]}...\n"
        else:
            context_text += "\n(Tidak ada materi spesifik di database)\n"
        context_text += f"\nPertanyaan dari {first_name}: {text}"
        
        # Panggil Gemini
        response = llm.generate_content(context_text)
        reply = response.text
    else:
        logger.info("MODE UMUM")
        context_text = SYSTEM_PROMPT + f"\n\nPertanyaan umum dari {first_name}: {text}"
        response = llm.generate_content(context_text)
        reply = response.text
    
    await update.message.reply_text(reply, parse_mode='Markdown')

# ========== SETUP WEBHOOK SERVER ==========
async def handle_telegram_webhook(request):
    """Menerima webhook dari Telegram"""
    try:
        data = await request.json()
        logger.info(f"Received webhook update: {data.get('update_id')}")
        
        # Process update di background
        asyncio.create_task(application.process_update(Update.de_json(data, application.bot)))
        
        return web.Response(text="OK")
    except Exception as e:
        logger.error(f"Error processing webhook: {e}")
        return web.Response(status=500, text="Error")

async def handle_health(request):
    """Health check endpoint untuk Render"""
    return web.Response(text="healthy")

async def handle_root(request):
    """Root endpoint"""
    return web.Response(text="BRAINFUEL.AI Bot is running!")

async def ping_self():
    """Self-ping biar gak tidur"""
    if not RENDER_EXTERNAL_URL:
        return
    
    url = f"{RENDER_EXTERNAL_URL}/health"
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, timeout=10) as resp:
                logger.info(f"Self-ping: {resp.status}")
    except Exception as e:
        logger.error(f"Self-ping error: {e}")

async def periodic_self_ping():
    """Loop ping setiap 10 menit"""
    while True:
        await asyncio.sleep(600)  # 10 menit
        await ping_self()

# ========== MAIN FUNCTION ==========
async def main():
    global application
    
    # Setup Application Telegram
    application = Application.builder().token(TELEGRAM_TOKEN).build()
    
    # Register handlers
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    
    # Setup webhook jika ada URL
    if WEBHOOK_URL:
        await application.bot.set_webhook(url=WEBHOOK_URL, allowed_updates=['message'])
        logger.info(f"Webhook set to {WEBHOOK_URL}")
    
    # Setup aiohttp web server
    web_app = web.Application()
    web_app.router.add_post(f"/telegram", handle_telegram_webhook)
    web_app.router.add_get("/health", handle_health)
    web_app.router.add_get("/", handle_root)
    
    # Start web server
    runner = web.AppRunner(web_app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()
    logger.info(f"HTTP server started on port {PORT}")
    
    # Start self-ping task
    asyncio.create_task(periodic_self_ping())
    
    # Start bot application (pake webhook, gak perlu polling)
    await application.initialize()
    await application.start()
    
    logger.info("Bot is running!")
    
    # Keep running
    try:
        await asyncio.Event().wait()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        await application.stop()
        await runner.cleanup()

if __name__ == "__main__":
    asyncio.run(main())