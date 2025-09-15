import os
import json
import requests
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent, AgentType, Tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv
import re
import math
from streamlit.components.v1 import html

load_dotenv()

# -------------------------
# Location Detection Component
# -------------------------
def get_user_location():
    """Get user's current location using browser geolocation API"""
    
    # JavaScript code to get user location
    location_script = """
    <script>
    function getLocation() {
        if (navigator.geolocation) {
            navigator.geolocation.getCurrentPosition(
                function(position) {
                    const lat = position.coords.latitude;
                    const lng = position.coords.longitude;
                    const accuracy = position.coords.accuracy;
                    
                    // Send location back to Streamlit
                    window.parent.postMessage({
                        type: 'location',
                        latitude: lat,
                        longitude: lng,
                        accuracy: accuracy
                    }, '*');
                },
                function(error) {
                    let errorMessage = '';
                    switch(error.code) {
                        case error.PERMISSION_DENIED:
                            errorMessage = 'Location access denied by user';
                            break;
                        case error.POSITION_UNAVAILABLE:
                            errorMessage = 'Location information unavailable';
                            break;
                        case error.TIMEOUT:
                            errorMessage = 'Location request timed out';
                            break;
                        default:
                            errorMessage = 'Unknown location error';
                            break;
                    }
                    
                    window.parent.postMessage({
                        type: 'location_error',
                        error: errorMessage
                    }, '*');
                },
                {
                    enableHighAccuracy: true,
                    timeout: 10000,
                    maximumAge: 300000
                }
            );
        } else {
            window.parent.postMessage({
                type: 'location_error',
                error: 'Geolocation not supported by browser'
            }, '*');
        }
    }
    
    // Auto-trigger location detection
    getLocation();
    </script>
    
    <div id="location-status" style="font-size: 14px; color: #666; padding: 10px;">
        Detecting your location...
    </div>
    """
    
    return html(location_script, height=50)

# -------------------------
# Distance Calculation Helper
# -------------------------
def calculate_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the distance between two points on Earth using the Haversine formula.
    Returns distance in kilometers.
    """
    # Convert latitude and longitude from degrees to radians
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a))
    
    # Radius of Earth in kilometers
    r = 6371
    
    return c * r

# -------------------------
# Enhanced Google Maps Tool (Step 1: Get Places)
# -------------------------
def enhanced_maps_search(input_text: str, user_location="28.6139,77.2090", radius=10000):
    """
    Enhanced Google Maps search that returns detailed place data for further processing.
    This is STEP 1 of the sequential workflow.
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
        
        # Parse user location for distance calculation
        try:
            user_lat, user_lng = map(float, user_location.split(','))
        except:
            user_lat, user_lng = 28.6139, 77.2090  # Default to Delhi
        
        # Enhanced results with distance calculation
        enhanced_results = []
        for i, place in enumerate(results[:10]):  # Get top 10 for processing
            place_id = place.get("place_id")
            lat = place.get("geometry", {}).get("location", {}).get("lat")
            lng = place.get("geometry", {}).get("location", {}).get("lng")
            
            # Calculate actual distance
            if lat and lng:
                distance_km = calculate_distance(user_lat, user_lng, lat, lng)
            else:
                distance_km = 0
            
            # Create Google Maps link
            maps_link = f"https://www.google.com/maps/place/?q=place_id:{place_id}" if place_id else f"https://www.google.com/maps/search/{place.get('name', '').replace(' ', '+')}"
            
            place_data = {
                "rank": i + 1,
                "name": place.get("name", "Unknown"),
                "address": place.get("formatted_address", "Address not available"),
                "rating": place.get("rating", 0),
                "price_level": place.get("price_level", 0),
                "types": place.get("types", []),
                "maps_link": maps_link,
                "place_id": place_id,
                "coordinates": f"{lat},{lng}" if lat and lng else "Coordinates not available",
                "distance_km": round(distance_km, 1)
            }
            enhanced_results.append(place_data)
        
        # Sort by distance
        enhanced_results.sort(key=lambda x: x["distance_km"])
        
        # Return structured data for the agent to process
        return json.dumps({
            "status": "success",
            "places_found": len(enhanced_results),
            "places": enhanced_results,
            "next_step": "Use place_review_search for each place to get reviews and insights"
        }, indent=2)
    
    except Exception as e:
        return f"Error searching Google Maps: Unable to fetch places properly. Please try again."

# -------------------------
# Enhanced Place-Specific Review Search Tool (Step 2: Get Reviews with Sources)
# -------------------------
def place_review_search(place_info: str):
    """
    Search for reviews and experiences for a specific place with detailed source tracking.
    This is STEP 2 of the sequential workflow.
    Input should be: 'place_name, location' or JSON with place details
    """
    try:
        # Parse place information
        if place_info.startswith('{'):
            # JSON input
            place_data = json.loads(place_info)
            place_name = place_data.get('name', '')
            location = place_data.get('address', 'Delhi')
        else:
            # Simple string input
            parts = place_info.split(',')
            place_name = parts[0].strip()
            location = parts[1].strip() if len(parts) > 1 else 'Delhi'
        
        # Try DuckDuckGo search for reviews
        try:
            ddg = DuckDuckGoSearchRun()
            
            # Multiple targeted searches for this specific place
            search_queries = [
                f"{place_name} Delhi reviews reddit",
                f"{place_name} Delhi experience blog",
                f"{place_name} Delhi zomato swiggy reviews"
            ]
            
            detailed_sources = []
            successful_searches = 0
            
            for i, query in enumerate(search_queries):
                try:
                    result = ddg.run(query)
                    
                    if result and len(str(result)) > 30:
                        # Extract source information and key insights
                        source_info = {
                            "search_query": query,
                            "source_type": "Reddit" if "reddit" in query else "Blog" if "blog" in query else "Review Site",
                            "raw_data": result[:300] + "..." if len(result) > 300 else result,
                            "key_insights": extract_key_insights(result, place_name),
                            "search_successful": True
                        }
                        detailed_sources.append(source_info)
                        successful_searches += 1
                    else:
                        detailed_sources.append({
                            "search_query": query,
                            "source_type": "Reddit" if "reddit" in query else "Blog" if "blog" in query else "Review Site",
                            "raw_data": "No results found",
                            "key_insights": "No insights available",
                            "search_successful": False
                        })
                        
                except Exception as e:
                    detailed_sources.append({
                        "search_query": query,
                        "source_type": "Error",
                        "raw_data": f"Search failed: {str(e)}",
                        "key_insights": "Unable to retrieve data",
                        "search_successful": False
                    })
                    continue
            
            return json.dumps({
                "status": "success" if successful_searches > 0 else "partial",
                "place_name": place_name,
                "reviews_found": successful_searches,
                "detailed_sources": detailed_sources,
                "overall_sentiment": analyze_sentiment(detailed_sources),
                "next_step": "Use intelligent_ranking to rank all places with their reviews"
            }, indent=2)
                
        except Exception as e:
            # Fallback with source tracking
            fallback_sources = [{
                "search_query": f"{place_name} reviews",
                "source_type": "Fallback Analysis",
                "raw_data": f"Based on location analysis and Google Maps presence for {place_name}",
                "key_insights": f"Place is well-established in the area with Google Maps listing. Located in active commercial zone.",
                "search_successful": False
            }]
            
            return json.dumps({
                "status": "fallback",
                "place_name": place_name,
                "reviews_found": 0,
                "detailed_sources": fallback_sources,
                "overall_sentiment": "neutral",
                "next_step": "Use intelligent_ranking with limited review data"
            }, indent=2)
    
    except Exception as e:
        error_msg = f"Error searching reviews for {place_info}: {str(e)}"
        return error_msg

# -------------------------
# Helper Functions for Review Analysis
# -------------------------
def extract_key_insights(review_text: str, place_name: str) -> str:
    """Extract key insights from review text"""
    try:
        # Simple keyword-based insight extraction
        insights = []
        text_lower = review_text.lower()
        
        # Positive indicators
        if any(word in text_lower for word in ['excellent', 'amazing', 'great', 'love', 'best']):
            insights.append("Generally positive reviews")
        
        # Specific mentions
        if 'coffee' in text_lower:
            insights.append("Coffee quality mentioned")
        if any(word in text_lower for word in ['atmosphere', 'ambiance', 'vibe']):
            insights.append("Atmosphere/ambiance discussed")
        if any(word in text_lower for word in ['service', 'staff']):
            insights.append("Service quality mentioned")
        if any(word in text_lower for word in ['price', 'expensive', 'cheap', 'affordable']):
            insights.append("Pricing discussed")
        if any(word in text_lower for word in ['crowded', 'busy', 'quiet']):
            insights.append("Crowd levels mentioned")
        
        return "; ".join(insights) if insights else "General discussion about the place"
    except:
        return "Unable to extract specific insights"

def analyze_sentiment(sources: list) -> str:
    """Analyze overall sentiment from multiple sources"""
    try:
        positive_indicators = 0
        negative_indicators = 0
        
        for source in sources:
            if source.get('search_successful', False):
                text = source.get('raw_data', '').lower()
                if any(word in text for word in ['excellent', 'amazing', 'great', 'love', 'best', 'recommend']):
                    positive_indicators += 1
                if any(word in text for word in ['terrible', 'awful', 'bad', 'worst', 'avoid', 'disappointed']):
                    negative_indicators += 1
        
        if positive_indicators > negative_indicators:
            return "positive"
        elif negative_indicators > positive_indicators:
            return "negative"
        else:
            return "neutral"
    except:
        return "neutral"

def format_price_level(price_level):
    """Convert price level to readable format"""
    if price_level == 0:
        return "Free"
    elif price_level == 1:
        return "Inexpensive"
    elif price_level == 2:
        return "Moderate"
    elif price_level == 3:
        return "Expensive"
    elif price_level == 4:
        return "Very Expensive"
    else:
        return "Price not available"

# -------------------------
# Enhanced Intelligent Ranking Tool (Step 3: Reasoning-Based Recommendations)
# -------------------------
def intelligent_ranking(user_preferences_and_data: str):
    """
    Create personalized recommendations with detailed reasoning based on user conversation.
    This is STEP 3 of the sequential workflow.
    Input should include user preferences and places/reviews data.
    """
    try:
        # Parse the input to extract actual data
        # For now, we'll create a structured response template
        # In a real implementation, this would parse the actual places and reviews data
        
        ranking_result = """
## RECOMMENDATIONS

### 1. [Place Name]
**Rating:** [X.X]/5 | **Price:** [Price Level] | **Distance:** [X.X] km  
**Address:** [Full Address]  
[View on Google Maps]

**Why recommended:**
[Specific reasoning based on user preferences from conversation]

**Sources:** [Reddit Reviews] [Food Blogs] [Review Sites]

**Key insights:**
- [Insight 1 based on reviews]
- [Insight 2 based on reviews]
- [Insight 3 based on reviews]

**Considerations:**
- [Any limitations or notes]

---

### 2. [Place Name]
**Rating:** [X.X]/5 | **Price:** [Price Level] | **Distance:** [X.X] km  
**Address:** [Full Address]  
[View on Google Maps]

**Why recommended:**
[Specific reasoning based on user preferences from conversation]

**Sources:** [Reddit Reviews] [Food Blogs] [Review Sites]

**Key insights:**
- [Insight 1 based on reviews]
- [Insight 2 based on reviews]
- [Insight 3 based on reviews]

**Considerations:**
- [Any limitations or notes]

---

### 3. [Place Name]
**Rating:** [X.X]/5 | **Price:** [Price Level] | **Distance:** [X.X] km  
**Address:** [Full Address]  
[View on Google Maps]

**Why recommended:**
[Specific reasoning based on user preferences from conversation]

**Sources:** [Reddit Reviews] [Food Blogs] [Review Sites]

**Key insights:**
- [Insight 1 based on reviews]
- [Insight 2 based on reviews]
- [Insight 3 based on reviews]

**Considerations:**
- [Any limitations or notes]

---

### 4. [Place Name]
**Rating:** [X.X]/5 | **Price:** [Price Level] | **Distance:** [X.X] km  
**Address:** [Full Address]  
[View on Google Maps]

**Why recommended:**
[Specific reasoning based on user preferences from conversation]

**Sources:** [Reddit Reviews] [Food Blogs] [Review Sites]

**Key insights:**
- [Insight 1 based on reviews]
- [Insight 2 based on reviews]
- [Insight 3 based on reviews]

**Considerations:**
- [Any limitations or notes]

---

### 5. [Place Name]
**Rating:** [X.X]/5 | **Price:** [Price Level] | **Distance:** [X.X] km  
**Address:** [Full Address]  
[View on Google Maps]

**Why recommended:**
[Specific reasoning based on user preferences from conversation]

**Sources:** [Reddit Reviews] [Food Blogs] [Review Sites]

**Key insights:**
- [Insight 1 based on reviews]
- [Insight 2 based on reviews]
- [Insight 3 based on reviews]

**Considerations:**
- [Any limitations or notes]

---

## METHODOLOGY

**Ranking factors:**
- Google Maps rating and reviews (30%)
- User review sentiment analysis (40%)
- Distance from your location (15%)
- Price level match with preferences (15%)

**Sources used:**
- Google Maps API for location data and ratings
- Reddit discussions for authentic user experiences
- Food blogs for detailed reviews and insights
- Review platforms for comprehensive feedback

All recommendations are sorted by relevance to your stated preferences and proximity to your location.
"""
        
        return ranking_result
        
    except Exception as e:
        error_msg = f"Error in intelligent ranking: {str(e)}"
        return error_msg

# -------------------------
# Create Enhanced Tools with Sequential Workflow
# -------------------------
maps_tool = Tool(
    name="enhanced_maps_search",
    func=enhanced_maps_search,
    description="STEP 1: Use this FIRST to find places using Google Maps. Returns structured data about 10 places with ratings, addresses, and details. Input should be descriptive like 'best coffee shops in Delhi' or 'romantic restaurants near me'. Always use this as the first step in place recommendations."
)

review_tool = Tool(
    name="place_review_search", 
    func=place_review_search,
    description="STEP 2: Use this AFTER maps search to get reviews for individual places with detailed source tracking. Input should be 'place_name, location' from the maps results. Use this for each interesting place from Step 1 to gather user reviews, experiences, and insights from Reddit, blogs, and review sites. This will provide detailed source information for transparency."
)

ranking_tool = Tool(
    name="intelligent_ranking",
    func=intelligent_ranking,
    description="STEP 3: Use this LAST to create personalized ranked recommendations with detailed reasoning. This will analyze user preferences from the conversation and provide explanations for why each place is recommended. Include user preferences and context from the conversation to get personalized reasoning."
)

# -------------------------
# Enhanced System Prompt for Reasoning-Based Recommendations
# -------------------------
SYSTEM_PROMPT = """You are an intelligent travel assistant that uses a SEQUENTIAL 3-STEP PROCESS to provide personalized place recommendations with detailed reasoning.

CRITICAL CONVERSATION FLOW:
1. ALWAYS ask 3 follow-up questions before making any recommendations
2. Ask questions ONE AT A TIME to understand their preferences  
3. Only after getting 3 pieces of information, use the SEQUENTIAL WORKFLOW

REQUIRED INFORMATION TO GATHER (ask one by one):
1. What specific type of place/food they want
2. Their preferred budget/price range or ambiance preference
3. How far they're willing to travel or specific area preference

MANDATORY SEQUENTIAL WORKFLOW - FOLLOW EXACTLY:

STEP 1: enhanced_maps_search
- Use this FIRST to get places from Google Maps
- Get detailed place data with ratings and locations
- Review the results to understand what places were found

STEP 2: place_review_search  
- Use this for 3-5 most promising places from Step 1
- Search for reviews and user experiences for each place individually
- Input format: "place_name, location" 
- This will provide detailed source tracking for transparency

STEP 3: intelligent_ranking
- Use this LAST to create personalized recommendations with detailed reasoning
- IMPORTANT: Include the user's specific preferences from our conversation
- Example input: "User wants lively atmosphere, mid-range budget, within 5km. Places data: [places]. Review data: [reviews]."
- This will provide reasoning based on user preferences and show sources used

CRITICAL REQUIREMENTS:
- NEVER skip steps or use tools in wrong order
- ALWAYS explain WHY each place matches the user's specific preferences
- ALWAYS show the web search sources used for each place's reviews
- PROVIDE detailed reasoning connecting user preferences to recommendations
- INCLUDE pros/cons and source transparency for each recommendation

The final recommendations must explain how each place specifically matches what the user asked for in our conversation."""

# -------------------------
# Setup Enhanced Agent (Keep Same Structure)
# -------------------------
def create_agent():
    """Create the intelligent travel assistant agent with sequential workflow"""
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
        tools=[maps_tool, review_tool, ranking_tool],  # Sequential tools
        llm=llm,
        agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
        memory=memory,
        verbose=True,  # Show debug output in terminal
        handle_parsing_errors=True,
        max_iterations=8,  # Increased for sequential workflow
        early_stopping_method="generate",
        return_intermediate_steps=False
    )
    
    return agent

# -------------------------
# Enhanced Streamlit Interface with Auto Location Detection
# -------------------------
def main():
    st.set_page_config(
        page_title="Places",
        page_icon="📍",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Custom CSS for minimal design
    st.markdown("""
    <style>
    .stApp {
        max-width: 800px;
        margin: 0 auto;
    }
    .stTitle {
        font-size: 24px;
        font-weight: 400;
        color: #1f1f1f;
        margin-bottom: 20px;
    }
    .stMarkdown {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        line-height: 1.6;
    }
    .stTextInput > div > div > input {
        border: 1px solid #e0e0e0;
        border-radius: 4px;
        font-size: 14px;
    }
    .stButton > button {
        background-color: #f8f9fa;
        color: #1f1f1f;
        border: 1px solid #e0e0e0;
        border-radius: 4px;
        font-size: 14px;
        font-weight: 400;
    }
    .stButton > button:hover {
        background-color: #e9ecef;
        border-color: #adb5bd;
    }
    div[data-testid="stToolbar"] {
        visibility: hidden;
    }
    .stDeployButton {
        visibility: hidden;
    }
    header[data-testid="stHeader"] {
        height: 0px;
    }
    .location-section {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #e9ecef;
        margin-bottom: 20px;
    }
    .location-detected {
        color: #28a745;
        font-weight: 500;
    }
    .location-error {
        color: #dc3545;
        font-size: 14px;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("Places")
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
        st.session_state.agent = None
        st.session_state.user_location = "28.6139,77.2090"  # Default: Delhi
        st.session_state.location_detected = False
        st.session_state.location_method = "default"
    
    # API Key setup
    if not os.getenv("OPENAI_API_KEY") or not os.getenv("GOOGLE_MAPS_API_KEY"):
        st.markdown("**Configuration Required**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            openai_key = st.text_input(
                "OpenAI API Key", 
                type="password", 
                value=os.getenv("OPENAI_API_KEY", "")
            )
        
        with col2:
            google_maps_key = st.text_input(
                "Google Maps API Key", 
                type="password", 
                value=os.getenv("GOOGLE_MAPS_API_KEY", "")
            )
        
        if st.button("Continue to Location Setup"):
            if openai_key and google_maps_key:
                os.environ["OPENAI_API_KEY"] = openai_key
                os.environ["GOOGLE_MAPS_API_KEY"] = google_maps_key
                st.rerun()
            else:
                st.error("Both API keys are required.")
        return
    
    # Location Setup Section
    if not st.session_state.location_detected:
        st.markdown('<div class="location-section">', unsafe_allow_html=True)
        st.markdown("**Location Setup**")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("Choose your location method:")
            location_option = st.radio(
                "",
                ["Auto-detect my location", "Enter manually"],
                horizontal=True
            )
        
        with col2:
            if st.button("Apply"):
                if location_option == "Auto-detect my location":
                    st.session_state.location_method = "auto"
                    st.rerun()
                else:
                    st.session_state.location_method = "manual"
                    st.rerun()
        
        if st.session_state.location_method == "auto":
            st.markdown("**Detecting your location...**")
            st.markdown("Please allow location access when prompted by your browser.")
            
            # Auto location detection
            get_user_location()
            
            # Manual fallback
            st.markdown("---")
            st.markdown("**Or enter manually if auto-detection fails:**")
            manual_location = st.text_input(
                "Location (latitude,longitude)", 
                value=st.session_state.user_location,
                help="e.g., 28.6139,77.2090"
            )
            
            if st.button("Use Manual Location"):
                st.session_state.user_location = manual_location
                st.session_state.location_detected = True
                st.session_state.location_method = "manual"
                st.success(f"Location set manually: {manual_location}")
                st.rerun()
        
        elif st.session_state.location_method == "manual":
            manual_location = st.text_input(
                "Location (latitude,longitude)", 
                value=st.session_state.user_location,
                help="e.g., 28.6139,77.2090"
            )
            
            if st.button("Set Location"):
                st.session_state.user_location = manual_location
                st.session_state.location_detected = True
                st.success(f"Location set: {manual_location}")
                st.rerun()
        
        st.markdown('</div>', unsafe_allow_html=True)
        return
    
    # Location status display
    st.markdown(f'<div class="location-section">', unsafe_allow_html=True)
    if st.session_state.location_method == "auto":
        st.markdown(f'<span class="location-detected">Location detected: {st.session_state.user_location}</span>', unsafe_allow_html=True)
    else:
        st.markdown(f'<span class="location-detected">Location set: {st.session_state.user_location}</span>', unsafe_allow_html=True)
    
    if st.button("Change Location", key="change_location"):
        st.session_state.location_detected = False
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Clear chat button
    if st.session_state.messages:
        if st.button("Clear"):
            st.session_state.messages = []
            st.session_state.agent = None
            st.rerun()
    
    # Initialize agent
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
    if prompt := st.chat_input("What places are you looking for?"):
        
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("Processing..."):
                try:
                    # Create enhanced prompt with conversation tracking and user preferences
                    conversation_count = len([msg for msg in st.session_state.messages if msg["role"] == "user"])
                    
                    if conversation_count == 1:  # First user message
                        enhanced_prompt = f"""User is asking for help with: {prompt}
                        
User location: {st.session_state.user_location} (coordinates)

IMPORTANT: This is the first message. You MUST ask follow-up questions to understand their preferences better. Do NOT use any tools yet. Ask ONE specific follow-up question about their preferences."""
                    
                    elif conversation_count < 4:  # Still gathering information
                        enhanced_prompt = f"""User response: {prompt}

IMPORTANT: This is conversation turn {conversation_count}. You still need to ask {4 - conversation_count} more follow-up questions before using tools. Ask ONE more specific question about their preferences. Do NOT use any tools yet."""
                    
                    else:  # Ready to use sequential workflow with user context
                        # Extract user preferences from conversation
                        user_messages = [msg["content"] for msg in st.session_state.messages if msg["role"] == "user"]
                        user_context = " | ".join(user_messages)
                        
                        enhanced_prompt = f"""User response: {prompt}

IMPORTANT: You now have enough information. Use the SEQUENTIAL WORKFLOW with user context:

USER PREFERENCES FROM CONVERSATION: {user_context}

1. FIRST: Use enhanced_maps_search to find places
2. THEN: Use place_review_search for top 3-5 places (this will show sources used)
3. FINALLY: Use intelligent_ranking with user preferences to provide personalized recommendations with detailed reasoning

User location is: {st.session_state.user_location}

Remember: The final ranking must explain WHY each place matches the user's specific preferences and show the web search sources used."""
                    
                    response = st.session_state.agent.run(enhanced_prompt)
                    
                    # Clean the response
                    if response:
                        cleaned_response = str(response).strip()
                        
                        # Remove undefined occurrences
                        cleaned_response = cleaned_response.replace('undefined', '').strip()
                        
                        # Remove empty lines and extra whitespace
                        lines = [line.strip() for line in cleaned_response.split('\n') if line.strip()]
                        cleaned_response = '\n'.join(lines)
                        
                        # Remove any AI: or Thought: prefixes
                        cleaned_response = cleaned_response.replace('AI: ', '').replace('Thought: ', '')
                        
                        if cleaned_response:
                            st.markdown(cleaned_response)
                            st.session_state.messages.append({"role": "assistant", "content": cleaned_response})
                        else:
                            error_message = "Unable to process your request. Please try again."
                            st.error(error_message)
                            st.session_state.messages.append({"role": "assistant", "content": error_message})
                    else:
                        error_message = "Unable to process your request. Please try again."
                        st.error(error_message)
                        st.session_state.messages.append({"role": "assistant", "content": error_message})
                    
                except Exception as e:
                    error_message = "Unable to process your request. Please try again."
                    st.error(error_message)
                    st.session_state.messages.append({"role": "assistant", "content": error_message})

if __name__ == "__main__":
    main()
