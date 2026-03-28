<div align="center">

<br/>

```

  ██╗███╗   ██╗████████╗███████╗██╗     ██╗     ██╗██████╗  ██████╗  ██████╗ 
  ██║████╗  ██║╚══██╔══╝██╔════╝██║     ██║     ██║██╔══██╗██╔═══██╗██╔════╝ 
  ██║██╔██╗ ██║   ██║   █████╗  ██║     ██║     ██║██║  ██║██║   ██║██║      
  ██║██║╚██╗██║   ██║   ██╔══╝  ██║     ██║     ██║██║  ██║██║   ██║██║      
  ██║██║ ╚████║   ██║   ███████╗███████╗███████╗██║██████╔╝╚██████╔╝╚██████╗ 
  ╚═╝╚═╝  ╚═══╝   ╚═╝   ╚══════╝╚══════╝╚══════╝╚═╝╚═════╝  ╚═════╝  ╚═════╝

                  ██████╗  █████╗                                             
                 ██╔═══██╗██╔══██╗                                            
                 ██║   ██║███████║                                            
                 ██║▄▄ ██║██╔══██║                                            
                 ╚██████╔╝██║  ██║                                            
                  ╚══▀▀═╝ ╚═╝  ╚═╝                                           

```

### **Ask anything. Get answers. From your own documents.**

<br/>

![Python](https://img.shields.io/badge/Python-3.10+-3b82f6?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-10b981?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-ff4b4b?style=for-the-badge&logo=streamlit&logoColor=white)
![Endee](https://img.shields.io/badge/Endee-Vector_DB-8b5cf6?style=for-the-badge&logoColor=white)

<br/>

</div>

---

## 🖼️ Screenshots

<div align="center">

**Clean, minimal home screen — ready for your documents**

<img src="frontend/ss/screenshot_home.png" alt="IntelliDoc QA Home Screen" width="100%" />

<br/><br/>

**Structured answers — Summary, Key Findings & Sources at a glance**

<img src="frontend/ss/screenshot_answer.png" alt="IntelliDoc QA Answer View" width="100%" />

</div>

---

## ✨ What is IntelliDoc QA?

**IntelliDoc QA** lets you have a conversation with your documents.

Upload a PDF, ask a question in plain English, and get a clear, structured answer — complete with a summary, key findings, and the exact sources it pulled from. No technical knowledge required.

> *"Instead of reading a 50-page research paper, just ask: 'What are the key findings?' and get the answer in seconds."*

<br/>

---

## 🎬 How It Works

```
  📄 You upload a PDF
        │
        ▼
  🔍 The system reads & indexes every sentence
        │
        ▼
  💬 You ask a question in plain English
        │
        ▼
  🧠 AI finds the most relevant parts of your document
        │
        ▼
  ✅ You get a clean, structured answer with sources
```

<br/>

---

## 🚀 Getting Started

### Step 1 — Open the App

Once the app is running, open your browser and go to:

```
http://localhost:8501
```

<br/>

### Step 2 — Upload Your Document

1. Look at the **left sidebar**
2. Click **"Browse files"** or drag and drop your PDF
3. Click **"📤 Upload Document"**
4. Wait for the ✅ confirmation — your document is now indexed!

> 💡 You can upload **multiple documents**. The system will search across all of them.

<br/>

### Step 3 — Ask a Question

Type your question in the chat box at the bottom of the screen and press **Enter**.

**Example questions you can ask:**
| Question | What it does |
|---|---|
| `Summarize the document` | Gives you a full overview |
| `What is the main topic?` | Identifies the core subject |
| `What are the key findings?` | Extracts important results |
| `What methods were used?` | Pulls out methodology details |
| `Who is the author?` | Finds specific factual details |

<br/>

### Step 4 — Read Your Answer

Every answer is structured into **3 clear sections**:

```
📄 Summary
   A concise paragraph of the most relevant information

🔍 Key Findings
   • Bullet-pointed highlights extracted from your document
   • Easy to scan and understand at a glance

📁 Sources
   `your-document.pdf`  ← exactly which file the answer came from
```

<br/>

---

## 💡 Tips for Best Results

- **Be specific** — *"What is the sample size of the study?"* works better than *"Tell me about the study"*
- **Ask follow-up questions** — the chat remembers your conversation history
- **Upload related documents** — you can ask questions across multiple files at once
- **Use plain language** — no need for technical or formal phrasing

<br/>

---

## 📁 Supported File Types

| Format | Support |
|--------|---------|
| PDF | ✅ Fully supported |
| TXT | ✅ Fully supported |
| DOCX | ✅ Fully supported |
| MD | ✅ Fully supported |

> Maximum file size: **200MB per file**

<br/>

---

## 🧹 Managing Your Documents

| Action | How to do it |
|--------|-------------|
| **Upload a new document** | Use the sidebar uploader |
| **See uploaded files** | Scroll down in the sidebar |
| **Clear the chat** | Click 🧹 *Clear Conversation* in the sidebar |
| **Remove all documents** | Click 🗑️ *Clear All Documents* in the sidebar |

<br/>

---

## ❓ Frequently Asked Questions

**Q: Is my data private?**
> Your documents are processed locally on your machine. Nothing is sent to external AI services — the entire pipeline runs on your own system.

**Q: Can I upload multiple documents?**
> Yes! Upload as many as you like. When you ask a question, the system searches across all of them and tells you which file the answer came from.

**Q: Why is my answer vague?**
> Try asking a more specific question. For example, instead of *"Tell me about AI"*, try *"What does the document say about AI in healthcare?"*

**Q: The upload failed — what do I do?**
> Make sure the backend server is running. If the issue persists, try re-uploading the file or refreshing the page.

**Q: Can I ask questions in languages other than English?**
> The system is optimised for English documents and questions. Other languages may work but results can vary.

<br/>

---

## 🛠️ Built With

| Technology | Role |
|------------|------|
| [FastAPI](https://fastapi.tiangolo.com/) | Backend API server |
| [Streamlit](https://streamlit.io/) | User interface |
| [Endee](https://endee.ai/) | Vector database for fast document search |
| [Sentence Transformers](https://www.sbert.net/) | Document understanding & embeddings |
| [spaCy](https://spacy.io/) | Natural language processing |
| [PyPDF2](https://pypdf2.readthedocs.io/) | PDF text extraction |

<br/>

---

<div align="center">

Made with ❤️ by **Sheihan Javaid**

*If you find this useful, consider giving it a ⭐ on GitHub!*

</div>