import os
import re
import textwrap
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from collections import Counter

from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ========== STEP 1: SCRAPE ==========
def scrape_url(url: str) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    resp = requests.get(url, timeout=15, headers=headers)
    resp.raise_for_status()
    html = resp.text

    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()

    text = soup.get_text(separator="\n")

    lines = [l.strip() for l in text.splitlines()]
    lines = [l for l in lines if l]
    text = "\n".join(lines)

    return text


# ========== STEP 2: CHIA NHỎ VĂN BẢN ==========
def chunk_text(text: str, max_chars: int = 1500):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current = ""

    for sent in sentences:
        if len(current) + len(sent) + 1 <= max_chars:
            current += (" " if current else "") + sent
        else:
            if current:
                chunks.append(current.strip())
            current = sent
    if current:
        chunks.append(current.strip())
    return chunks


# ========== STEP 3: CHỌN ĐOẠN LIÊN QUAN ==========
def simple_rank_chunks(chunks, question, top_k=5):
    def tokenize(text):
        return [w.lower() for w in re.findall(r"\w+", text)]

    q_tokens = tokenize(question)
    q_counts = Counter(q_tokens)
    scores = []

    for idx, chunk in enumerate(chunks):
        c_tokens = tokenize(chunk)
        c_counts = Counter(c_tokens)
        score = sum(min(q_counts[w], c_counts.get(w, 0)) for w in q_counts)
        scores.append((score, idx, chunk))

    scores.sort(reverse=True, key=lambda x: x[0])
    filtered = [x for x in scores if x[0] > 0]

    if not filtered:
        return chunks[:top_k]
    return [c for _, _, c in filtered[:top_k]]


# ========== STEP 4: GỌI LLM ==========
def ask_llm(question: str, context_chunks):
    context_text = "\n\n---\n\n".join(context_chunks)

    system_prompt = (
        "Bạn là một trợ lý trả lời câu hỏi dựa trên nội dung trang web đã được cung cấp.\n"
        "Chỉ sử dụng thông tin trong CONTEXT để trả lời. Nếu không tìm thấy, hãy nói 'Mình không chắc thông tin đó có trong trang này.'\n"
    )

    user_content = f"CONTEXT:\n{context_text}\n\n---\n\nCÂU HỎI: {question}"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content.strip()


# ========== STEP 5: CLI LOOP ==========
def cli_loop(url: str):
    print(f"Đang scrape nội dung từ: {url}")
    text = scrape_url(url)
    print(f"Độ dài văn bản: {len(text)} ký tự")

    chunks = chunk_text(text, max_chars=1500)
    print(f"Đã chia thành {len(chunks)} đoạn.\n")

    print("=== CHẾ ĐỘ HỎI ĐÁP THEO NỘI DUNG TRANG WEB ===")
    print("Nhập câu hỏi (hoặc gõ 'exit' để thoát).")

    while True:
        try:
            question = input("\n_ Câu hỏi: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nThoát.")
            break

        if question.lower() in ["exit", "quit", "q"]:
            print("Tạm biệt")
            break
        if not question:
            continue

        related_chunks = simple_rank_chunks(chunks, question, top_k=5)
        print("\n_Đang tìm trong nội dung trang...")

        answer = ask_llm(question, related_chunks)

        print("\n_Trả lời:")
        print(textwrap.fill(answer, width=90))


# ========== MAIN ==========
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Cách dùng:")
        print("  python web_qa_cli.py https://en.wikipedia.org/wiki/Yann_LeCun")
        sys.exit(1)

    url = sys.argv[1]
    cli_loop(url)