import streamlit as st
import time

# Set page config FIRST
st.set_page_config(
    page_title="MemorAI - Long-Form Memory System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better aesthetics
st.markdown("""
<style>
    .stChatMessage {
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

try:
    from memory_system.core.orchestrator import ConversationOrchestrator
    from memory_system.models.memory import MemoryType
except ImportError:
    st.error("Could not import memory_system components. Make sure running from project root.")
    st.stop()

# Initialize session state for Orchestrator
if "orchestrator" not in st.session_state:
    try:
        # Create a unique session per browser tab/reload? 
        # Actually, let's persist one session ID for simplicity in testing
        st.session_state.orchestrator = ConversationOrchestrator(session_id="streamlit_demo")
        st.toast("Brain Activated! 🧠", icon="✅")
    except ValueError as e:
        st.error(f"Initialization Error: {e}")
        st.warning("Please ensure your `.env` file contains a valid `GROQ_API_KEY`.")
        st.stop()

# Initialize chat history if empty
if "messages" not in st.session_state:
    st.session_state.messages = []
    # Add welcome message
    welcome_msg = "Hello! I'm your memory-augmented AI assistant. I can remember important preferences you choose to share, such as availability or language. Try sharing your name, favorite color, or work schedule!"
    st.session_state.messages.append({"role": "assistant", "content": welcome_msg})

# ─────────────────────────────────────────────────────────────
# SIDEBAR: MEMORY INSPECTOR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧠 Active Memory")
    
    orch = st.session_state.orchestrator
    memories = orch.get_all_memories()
    
    # Metrics
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Memories", len(memories))
    with col2:
        st.metric("Turns", orch.turn_number)
    
    st.divider()

    if not memories:
        st.info("No memories extracted yet. Chat to form memories!")
    else:
        # Group memories
        type_emoji = {
            MemoryType.PREFERENCE: "❤️",
            MemoryType.CONSTRAINT: "🚫",
            MemoryType.FACT: "📝"
        }
        
        # Sort by updated turn (most recent first)
        sorted_memories = sorted(memories, key=lambda x: x.last_updated_turn, reverse=True)
        
        for mem in sorted_memories:
            with st.expander(f"{type_emoji[mem.type]} **{mem.key}**", expanded=True):
                st.write(f"**Value:** `{mem.value}`")
                st.caption(f"Origin Turn: {mem.origin_turn} | Last Used Turn: {mem.last_updated_turn}")
                st.caption(f"Confidence: {mem.confidence:.2f}")
                
    st.divider()
    if st.button("🗑️ Forget Everything", type="primary", use_container_width=True):
        orch.reset_session()
        st.session_state.messages = []
        st.rerun()

# ─────────────────────────────────────────────────────────────
# MAIN CHAT INTERFACE
# ─────────────────────────────────────────────────────────────

st.header("💬 Long-Form Conversation")

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input
if prompt := st.chat_input("What would you like to share?"):
    # 1. Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Generate and stream response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        try:
            # Get iterator from Orchestrator
            stream = st.session_state.orchestrator.process_turn_stream(prompt)
            
            for chunk in stream:
                full_response += chunk
                message_placeholder.markdown(full_response + "▌")
                
            # Final touch
            message_placeholder.markdown(full_response)
            
        except Exception as e:
            st.error(f"Error generating response: {e}")
            full_response = "I encountered an error. Please check your API key."
    
    # 3. Save assistant message
    st.session_state.messages.append({"role": "assistant", "content": full_response})
    
    # 4. Refresh to update sidebar memories immediately
    st.rerun()
