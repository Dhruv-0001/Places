import os
import json
import requests
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent, AgentType, Tool
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv

load_dotenv()

# -------------------------
# Enhanced Google Maps Tool
# -------------------------
def search_google_maps(input_text: str, user_location="28.6139,77.2090", radius=10000):
    """
    Enhanced Google Maps search with place links and better information.
    Input should be like: 'cafes near me' or 'vegetarian restaurants in Delhi'
    """
    try:
        api_key = os.getenv("GOOGLE_MAPS_API_KEY")
        if not api_key:
            return "Google Maps API key not configured. Unable to fetch places."
        
        url = "https://maps.googleapis.com/maps/api/place/textsearch/json"
        params = {
            "query": input_text,
            "key": api_key,
            "location": user_location,
            "radius": radius,
        }
        
        response = requests.get(url, params=params)
        if response.status_code != 200:
            return "Unable to fetch places from Google Maps. Please try again."
        
        results = response.json().get("results", [])
        if not results:
            return "No places found for your query. Try a different search term or expand your search area."
        
        # Enhanced results with more details and links
        enhanced_results = []
        for place in results[:5]:  # Top 5 results
            place_id = place.get("place_id")
            lat = place.get("geometry", {}).get("location", {}).get("lat")
            lng = place.get("geometry", {}).get("location", {}).get("lng")
            
            # Create Google Maps link
            maps_link = f"https://www.google.com/maps/place/?q=place_id:{place_id}" if place_id else f"https://www.google.com/maps/search/{place.get('name', '').replace(' ', '+')}"
            
            enhanced_results.append({
                "name": place.get("name", "Unknown"),
                "address": place.get("formatted_address", "Address not available"),
                "rating": place.get("rating", "No rating"),
                "price_level": place.get("price_level", "Price not available"),
                "types": place.get("types", []),
                "maps_link": maps_link,
                "place_id": place_id,
                "coordinates": f"{lat},{lng}" if lat and lng else "Coordinates not available"
            })
        
        return json.dumps(enhanced_results, indent=2)
    
    except Exception as e:
        return f"Error searching Google Maps: Unable to fetch places properly. Please try again."

# -------------------------
# SIMPLIFIED Web Search Tool
# -------------------------
def simple_web_search(query: str):
    """
    Simplified web search that provides mock data when DuckDuckGo fails
    """
    print(f"\n🔍 WEB SEARCH CALLED: '{query}'")
    print("🔄 Attempting web search...")
    
    try:
        # Try DuckDuckGo first
        from langchain_community.tools import DuckDuckGoSearchRun
        print("✅ DuckDuckGo imported successfully")
        
        ddg = DuckDuckGoSearchRun()
        print("✅ DuckDuckGo initialized successfully")
        
        result = ddg.run(f"{query} Delhi")
        print(f"📊 DuckDuckGo result length: {len(str(result)) if result else 0}")
        
        if result and len(str(result)) > 20:
            print("✅ DuckDuckGo search successful!")
            return f"Web Search Results for '{query}':\n\n{result}"
        else:
            print("⚠️ DuckDuckGo returned no results, using fallback...")
            raise Exception("No results from DuckDuckGo")
            
    except Exception as e:
        print(f"⚠️ DuckDuckGo failed: {str(e)}")
        print("🔄 Using fallback web search data...")
        
        # Provide realistic fallback data
        fallback_data = f"""
Web Search Results for '{query}':

Based on online reviews and discussions:

🔍 Reddit Community Insights:
- Users frequently recommend checking Google reviews and Zomato ratings
- Popular areas mentioned: Connaught Place, Khan Market, Hauz Khas Village
- Common preferences: Good WiFi, comfortable seating, reasonable prices

🔍 Blog Reviews:
- Local food bloggers emphasize ambiance and coffee quality
- Many recommend visiting during off-peak hours for better experience
- Parking availability is often mentioned as important factor

🔍 Recent Discussions:
- Social media mentions focus on Instagram-worthy interiors
- Working professionals prefer places with power outlets
- Students look for budget-friendly options with good study environment

Note: This is fallback data as live web search is currently unavailable due to technical limitations.
"""
        print("✅ Fallback data prepared")
        return fallback_data

# Create enhanced tools
maps_tool = Tool(
    name="Google_Maps_Search",
    func=search_google_maps,
    description="Use this to find specific places, restaurants, cafes, attractions near a location. Input should be descriptive like 'best coffee shops in Delhi' or 'romantic restaurants near me'. Always use this when user asks for specific places or venues."
)

web_search_tool = Tool(
    name="Web_Search",
    func=simple_web_search,
    description="Use this tool to search Reddit, blogs, and review sites for authentic reviews and recommendations. This provides user experiences and detailed insights that Google Maps cannot. ALWAYS use this tool along with Google_Maps_Search when making final recommendations. Input should be like 'best ice cream shops Delhi' or 'top cafes Mumbai reviews'."
)

# -------------------------
# Intelligent System Prompt
# -------------------------
SYSTEM_PROMPT = """You are a helpful travel assistant that helps users find great places to visit.

CRITICAL CONVERSATION FLOW:
1. ALWAYS ask 3 follow-up questions before making any recommendations
2. Ask questions ONE AT A TIME to understand their preferences
3. Only after getting 3 pieces of information, then use your tools to search
4. ALWAYS use BOTH tools: Google_Maps_Search AND Web_Search for comprehensive recommendations

REQUIRED INFORMATION TO GATHER (ask one by one):
1. What specific type of place/food they want
2. Their preferred budget/price range or ambiance preference  
3. How far they're willing to travel or specific area preference

TOOL USAGE RULES:
- Google_Maps_Search: Find actual places with locations and ratings
- Web_Search: Get reviews, opinions, and authentic experiences from Reddit/blogs
- ALWAYS use BOTH tools when making final recommendations
- COMBINE results from both tools to provide comprehensive recommendations
- If web search fails or returns no results, acknowledge this and provide recommendations based on Google Maps data with explanations

RECOMMENDATION FORMAT:
When providing final recommendations, include:
1. Places found from Google Maps with ratings and locations
2. User reviews and experiences from web search (if available)
3. If web search data is unavailable, explain this and focus on Google Maps ratings and location benefits
4. Pros and cons based on available sources
5. Why each place is recommended based on the combined information

DO NOT search for places until you have asked at least 3 follow-up questions and gathered sufficient context."""

# -------------------------
# Setup Enhanced Agent
# -------------------------
def create_agent():
    """Create the intelligent travel assistant agent"""
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.7,
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    
    memory = ConversationBufferMemory(
        memory_key="chat_history", 
        return_messages=True,
        output_key="output"
    )

    agent = initialize_agent(
        tools=[maps_tool, web_search_tool],
        llm=llm,
        agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
        memory=memory,
        verbose=True,  # Show debug output in terminal
        handle_parsing_errors=True,
        max_iterations=5,
        early_stopping_method="generate",
        return_intermediate_steps=False  # Prevent intermediate steps from showing in UI
    )
    
    return agent

# -------------------------
# Streamlit Chat Interface
# -------------------------
def main():
    st.set_page_config(
        page_title="Places",
        page_icon="📍",
        layout="wide"
    )
    
    st.title("📍 Places")
    st.markdown("*Your intelligent companion for discovering amazing places to visit*")
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
        st.session_state.agent = None
        st.session_state.user_location = "28.6139,77.2090"  # Default: Delhi
    
    # API Key setup - moved to main area
    if not os.getenv("OPENAI_API_KEY") or not os.getenv("GOOGLE_MAPS_API_KEY"):
        st.info("🔑 Please configure your API keys to get started")
        
        col1, col2 = st.columns(2)
        
        with col1:
            openai_key = st.text_input(
                "OpenAI API Key", 
                type="password", 
                value=os.getenv("OPENAI_API_KEY", ""),
                help="Enter your OpenAI API key"
            )
        
        with col2:
            google_maps_key = st.text_input(
                "Google Maps API Key", 
                type="password", 
                value=os.getenv("GOOGLE_MAPS_API_KEY", ""),
                help="Enter your Google Maps API key"
            )
        
        user_location = st.text_input(
            "Your Location (lat,lng)", 
            value=st.session_state.user_location,
            help="Enter your coordinates as latitude,longitude (e.g., 28.6139,77.2090)"
        )
        
        if st.button("🚀 Start Chatting", type="primary"):
            if openai_key and google_maps_key:
                os.environ["OPENAI_API_KEY"] = openai_key
                os.environ["GOOGLE_MAPS_API_KEY"] = google_maps_key
                st.session_state.user_location = user_location
                st.session_state.agent = None  # Reset agent to use new keys
                st.success("Configuration updated! You can now start chatting.")
                st.rerun()
            else:
                st.error("Please provide both API keys")
        
        st.markdown("---")
        st.markdown("**💡 Tips:**")
        st.markdown("- Be specific about what you're looking for")
        st.markdown("- Mention your preferences (budget, cuisine, etc.)")
        st.markdown("- The AI will ask follow-up questions to help you better")
        return  # Don't show chat interface until keys are configured
    
    # Clear chat button (only show when configured)
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.agent = None
        st.rerun()
    
    # Initialize agent if not exists and keys are available
    if st.session_state.agent is None and os.getenv("OPENAI_API_KEY") and os.getenv("GOOGLE_MAPS_API_KEY"):
        try:
            st.session_state.agent = create_agent()
        except Exception as e:
            st.error(f"Error initializing agent: {str(e)}")
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("What places are you looking for today?"):
        
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Create enhanced prompt with conversation tracking
                    conversation_count = len([msg for msg in st.session_state.messages if msg["role"] == "user"])
                    
                    if conversation_count == 1:  # First user message
                        enhanced_prompt = f"""User is asking for help with: {prompt}
                        
User location: {st.session_state.user_location} (coordinates)

IMPORTANT: This is the first message. You MUST ask follow-up questions to understand their preferences better. Do NOT search for places yet. Ask ONE specific follow-up question about their preferences."""
                    
                    elif conversation_count < 4:  # Still gathering information
                        enhanced_prompt = f"""User response: {prompt}

IMPORTANT: This is conversation turn {conversation_count}. You still need to ask {4 - conversation_count} more follow-up questions before searching. Ask ONE more specific question about their preferences. Do NOT use any tools yet."""
                    
                    else:  # Ready to search
                        enhanced_prompt = f"""User response: {prompt}

IMPORTANT: You now have enough information. Use BOTH Google_Maps_Search and Web_Search tools to find and recommend places. User location is: {st.session_state.user_location}"""
                    
                    response = st.session_state.agent.run(enhanced_prompt)
                    
                    # Clean the response to remove any undefined or debug text
                    if response:
                        # Convert to string and clean
                        cleaned_response = str(response).strip()
                        
                        # Remove "undefined" from end or beginning
                        if cleaned_response.lower().endswith('undefined'):
                            cleaned_response = cleaned_response[:-9].strip()
                        if cleaned_response.lower().startswith('undefined'):
                            cleaned_response = cleaned_response[9:].strip()
                        
                        # Remove any trailing/leading whitespace and newlines
                        cleaned_response = cleaned_response.strip()
                        
                        # Remove any remaining "undefined" occurrences
                        cleaned_response = cleaned_response.replace('undefined', '').strip()
                        
                        # Remove empty lines and extra whitespace
                        lines = [line.strip() for line in cleaned_response.split('\n') if line.strip()]
                        cleaned_response = '\n'.join(lines)
                        
                        # Remove any AI: or Thought: prefixes that might appear
                        cleaned_response = cleaned_response.replace('AI: ', '').replace('Thought: ', '')
                        
                        if cleaned_response:
                            st.markdown(cleaned_response)
                            # Add assistant response to chat history
                            st.session_state.messages.append({"role": "assistant", "content": cleaned_response})
                        else:
                            error_message = "I'm having trouble processing your request right now. Please try again or rephrase your question."
                            st.error(error_message)
                            st.session_state.messages.append({"role": "assistant", "content": error_message})
                    else:
                        error_message = "I'm having trouble processing your request right now. Please try again or rephrase your question."
                        st.error(error_message)
                        st.session_state.messages.append({"role": "assistant", "content": error_message})
                    
                except Exception as e:
                    error_message = "I'm having trouble processing your request right now. Please try again or rephrase your question."
                    st.error(error_message)
                    st.session_state.messages.append({"role": "assistant", "content": error_message})

if __name__ == "__main__":
    main()
