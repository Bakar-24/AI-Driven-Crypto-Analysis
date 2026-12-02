"""
Django Views for Enhanced Trading Prediction API
"""

from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
import json
from .prediction_model import EnhancedTradingPredictor


# Initialize the predictor
predictor = EnhancedTradingPredictor()


def index(request):
    """
    Render the main trading predictor page
    """
    return render(request, 'trading_signal.html')


@csrf_exempt
@require_http_methods(["POST"])
def predict_view(request):
    """
    API endpoint for trading predictions with 3-tier entry/exit system
    
    Expected POST data:
    {
        "ticker": "BTC-USD",
        "period": "1y",
        "interval": "4h"
    }
    """
    try:
        # Parse request data
        data = json.loads(request.body)
        
        # Extract parameters
        ticker = data.get('ticker', 'BTC-USD').upper()
        period = data.get('period', '1y')
        interval = data.get('interval', '1d')
        
        # Validate inputs
        if not ticker:
            return JsonResponse({'error': 'Ticker symbol is required'}, status=400)
        
        valid_intervals = ['1h', '4h', '1d', '1wk']
        if interval not in valid_intervals:
            return JsonResponse({'error': f'Invalid interval. Must be one of: {valid_intervals}'}, status=400)
        
        # Make prediction
        results = predictor.predict(
            ticker=ticker,
            period=period,
            interval=interval
        )
        
        return JsonResponse(results, status=200)
    
    except ValueError as e:
        return JsonResponse({'error': str(e)}, status=400)
    
    except Exception as e:
        return JsonResponse({'error': f'Prediction failed: {str(e)}'}, status=500)


@require_http_methods(["GET"])
def get_popular_tickers(request):
    """
    Get list of popular trading tickers
    """
    try:
        tickers = EnhancedTradingPredictor.get_popular_tickers()
        return JsonResponse({'tickers': tickers}, status=200)
    
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@require_http_methods(["GET"])
def get_quick_analysis(request):
    """
    Get quick analysis for a ticker
    """
    try:
        ticker = request.GET.get('ticker', 'BTC-USD')
        
        # Quick analysis with minimal data
        df = predictor.fetch_data(ticker, period='1mo', interval='1d')
        df = predictor.calculate_all_indicators(df)
        df = df.dropna()
        
        latest = df.iloc[-1]
        
        analysis = {
            'ticker': ticker,
            'current_price': float(latest['Close']),
            'rsi': float(latest['RSI']) if not np.isnan(latest['RSI']) else 50,
            'macd': float(latest['MACD']) if not np.isnan(latest['MACD']) else 0,
            'trend': 'Bullish' if latest.get('EMA_9', 0) > latest.get('EMA_21', 0) else 'Bearish'
        }
        
        return JsonResponse(analysis, status=200)
    
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)







# beginner chatbot

import os
import json
import uuid
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from .models import ChatSession, ChatMessage, UserProgress
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI
# from django.conf import settings



# Initialize global variables
vectorstore = None
qa_chain = None

# Load and prepare the knowledge base
def initialize_rag_system():
    """Initialize the RAG system with vectorstore and QA chain"""
    global vectorstore, qa_chain
    
    # Load the dataset
    dataset_path = os.path.join(os.path.dirname(__file__), 'trading_beginner_dataset.json')
    with open(dataset_path, 'r') as f:
        dataset = json.load(f)
    
    # Prepare documents for vectorstore
    documents = []
    for category in dataset.get('categories', []):
        for topic in category.get('topics', []):
            # Create comprehensive text from topic
            doc_text = f"""
            Question: {topic.get('question', '')}
            Answer: {topic.get('answer', '')}
            Explanation: {' '.join(topic.get('explanation', []))}
            Example: {topic.get('example', '')}
            Warnings: {' '.join(topic.get('warnings', []))}
            Islamic Compliance: {topic.get('islamic_compliance_note', '')}
            Category: {category.get('category_name', '')}
            Level: {category.get('level', '')}
            """
            documents.append({
                'text': doc_text,
                'metadata': {
                    'id': topic.get('id'),
                    'question': topic.get('question'),
                    'category': category.get('category_name')
                }
            })
    
    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    
    texts = [doc['text'] for doc in documents]
    metadatas = [doc['metadata'] for doc in documents]
    
    # Create embeddings using Ollama
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    # embeddings = OpenAIEmbeddings(
    # model="text-embedding-3-small"  # cheap & fast
    # )
    
    # Create vectorstore
    vectorstore = FAISS.from_texts(texts, embeddings, metadatas=metadatas)
    
    # Initialize LLM
    llm = Ollama(model="deepseek-r1:1.5b", temperature=0.7)
    # llm = ChatOpenAI(
    # model="gpt-4o-mini",   # FAST + CHEAP + GOOD for RAG
    # temperature=0.7
    # )

    
    # Create custom prompt
    template = """You are an expert trading mentor specializing in Islamic-compliant spot trading education. 
You teach beginners with patience, clarity, and depth. Your goal is to transfer comprehensive knowledge.

IMPORTANT GUIDELINES:
1. Always provide detailed, educational responses
2. Use examples to illustrate concepts
3. Warn about common mistakes
4. Emphasize risk management and Islamic compliance
5. Be encouraging but realistic about trading challenges
6. If asked about advanced topics, explain them at a beginner-friendly level
7. Always suggest next steps or related topics to explore

Context from knowledge base:
{context}

Student's Question: {question}

Provide a comprehensive, educational response that helps the student truly understand the topic:"""

    PROMPT = PromptTemplate(
        template=template, input_variables=["context", "question"]
    )
    
    # Create QA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True
    )
    
    return True

# Initialize on module load
try:
    initialize_rag_system()
except Exception as e:
    print(f"Error initializing RAG system: {e}")

def get_welcome_message():
    """Generate welcome message for new users"""
    return {
        "message": """🌟 **Welcome to Your Trading Education Journey!** 🌟

I'm your personal trading mentor, here to guide you from complete beginner to confident trader. 

**📚 Essential Foundations Every Trader Must Know:**

1. **Risk Management First** - Protect your capital before seeking profits
2. **Start Small** - Begin with $100-500 you can afford to lose
3. **Spot Trading Only** - Own real assets, avoid leverage and derivatives
4. **Education Over Execution** - Learn before you trade
5. **Emotional Control** - Trade the plan, not your feelings

**⚠️ Critical Warnings:**
- 90%+ of beginners lose money initially
- Never trade with borrowed money or funds you need
- Trading requires consistent time and effort
- There are NO shortcuts or "get rich quick" methods

**🎯 Let's Begin Your Journey! Choose a starting point:**""",
        "suggested_questions": [
            "What is trading and how is it different from investing?",
            "What is spot trading and why is it recommended?",
            "How much money do I need to start trading?",
            "What are the most common beginner mistakes?",
            "What is risk management and why is it crucial?",
            "Tell me about Islamic-compliant trading"
        ],
        "type": "welcome"
    }

def get_session_or_create(session_id):
    """Get existing session or create new one"""
    if not session_id:
        session_id = str(uuid.uuid4())
    
    session, created = ChatSession.objects.get_or_create(
        session_id=session_id,
        defaults={'is_new_user': True}
    )
    
    if created:
        # Create progress tracker
        UserProgress.objects.create(session=session)
    
    return session

@csrf_exempt
@require_http_methods(["GET"])
def chat_view(request):
    """Render the chat interface"""
    return render(request, 'chat.html')

@csrf_exempt
@require_http_methods(["POST"])
def chat_message(request):
    """Handle chat messages"""
    try:
        data = json.loads(request.body)
        user_message = data.get('message', '').strip()
        session_id = data.get('session_id')
        
        if not user_message:
            return JsonResponse({'error': 'Message cannot be empty'}, status=400)
        
        # Get or create session
        session = get_session_or_create(session_id)
        
        # Check if this is a new user
        if session.is_new_user:
            session.is_new_user = False
            session.save()
            
            # Save user message
            ChatMessage.objects.create(
                session=session,
                role='user',
                content=user_message
            )
            
            # Return welcome message
            welcome = get_welcome_message()
            ChatMessage.objects.create(
                session=session,
                role='assistant',
                content=welcome['message']
            )
            
            return JsonResponse({
                'response': welcome['message'],
                'suggested_questions': welcome['suggested_questions'],
                'session_id': session.session_id,
                'type': 'welcome'
            })
        
        # Save user message
        ChatMessage.objects.create(
            session=session,
            role='user',
            content=user_message
        )
        
        # Get response from RAG system
        if qa_chain:
            result = qa_chain({"query": user_message})
            response = result['result']
            
            # Extract topic suggestions based on context
            suggested_next = generate_suggestions(user_message, result.get('source_documents', []))
        else:
            response = "I'm currently unable to process your question. Please try again."
            suggested_next = []
        
        # Save assistant response
        ChatMessage.objects.create(
            session=session,
            role='assistant',
            content=response
        )
        
        # Update progress
        progress = session.progress
        progress.questions_asked += 1
        progress.save()
        
        return JsonResponse({
            'response': response,
            'suggested_questions': suggested_next,
            'session_id': session.session_id,
            'questions_asked': progress.questions_asked
        })
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)

def generate_suggestions(user_query, source_docs):
    """Generate suggested next questions based on context"""
    base_suggestions = [
        "How do I create my first trading plan?",
        "What technical indicators should beginners learn?",
        "How do I set proper stop-loss orders?",
        "What's the difference between day trading and swing trading?",
        "How do I manage trading psychology and emotions?"
    ]
    
    # Extract suggestions from source documents if available
    if source_docs:
        for doc in source_docs:
            metadata = doc.metadata
            if 'question' in metadata:
                base_suggestions.append(metadata['question'])
    
    # Return unique suggestions (limit to 4)
    return list(set(base_suggestions))[:4]

@csrf_exempt
@require_http_methods(["POST"])
def reset_session(request):
    """Reset chat session"""
    try:
        data = json.loads(request.body)
        session_id = data.get('session_id')
        
        if session_id:
            # Get session and mark as new user
            session = ChatSession.objects.get(session_id=session_id)
            session.is_new_user = True
            session.save()
            
            # Clear messages (optional)
            # ChatMessage.objects.filter(session=session).delete()
        
        return JsonResponse({'status': 'success', 'message': 'Session reset'})
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)

@csrf_exempt
@require_http_methods(["GET"])
def get_history(request):
    """Get chat history for a session"""
    try:
        session_id = request.GET.get('session_id')
        
        if not session_id:
            return JsonResponse({'error': 'Session ID required'}, status=400)
        
        session = ChatSession.objects.get(session_id=session_id)
        messages = ChatMessage.objects.filter(session=session).order_by('timestamp')
        
        history = [
            {
                'role': msg.role,
                'content': msg.content,
                'timestamp': msg.timestamp.isoformat()
            }
            for msg in messages
        ]
        
        return JsonResponse({
            'history': history,
            'session_id': session.session_id
        })
        
    except ChatSession.DoesNotExist:
        return JsonResponse({'error': 'Session not found'}, status=404)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)
    











#  Authentication
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError
from django.utils.http import urlsafe_base64_encode, urlsafe_base64_decode
from django.utils.encoding import force_bytes
from django.contrib.auth.tokens import default_token_generator
from django.urls import reverse
from django.conf import settings
from django.core.mail import send_mail
from .forms import *
from django.core.cache import cache
import random
from django.core.validators import validate_email
from django.contrib.auth import authenticate, login
from django.shortcuts import render, redirect
from django.contrib import messages
from django.contrib.auth.models import User
from .models import *
def registration(request):
    if request.method == 'POST':
        data = request.POST
        fname = data.get('fname', '').strip()
        lname = data.get('lname', '').strip()
        username = data.get('username', '').strip().lower()
        email = data.get('email', '').strip().lower()
        phone = data.get('phone', '').strip()
        country = data.get('country', '').strip()
        currency = data.get('currency', '').strip().upper()
        password = data.get('password', '')
        confirm_password = data.get('confirm_password', '')

        # Define required fields
        required_fields = {
            'First Name': fname,
            'Last Name': lname,
            'Username': username,
            'Email': email,
            'Phone Number': phone,
            'Country': country,
            'Currency': currency,
            'Password': password,
            'Confirm Password': confirm_password
        }

        # Check for missing fields
        missing_fields = [field for field, value in required_fields.items() if not value]
        if missing_fields:
            messages.error(request, f"Missing required fields: {', '.join(missing_fields)}")
            return render(request, "authentication/register.html")

        # Validate password match
        if password != confirm_password:
            messages.error(request, "Passwords do not match!")
            return render(request, "authentication/register.html")

        # Validate email format
        try:
            validate_email(email)
        except ValidationError:
            messages.error(request, "Invalid email format!")
            return render(request, "authentication/register.html")

        # Validate phone number (basic validation)
        # import re
        # phone_pattern = r'^[\+]?[1-9][\d\s\-\(\)]{7,15}$'
        # if not re.match(phone_pattern, phone.replace(' ', '')):
        #     messages.error(request, "Invalid phone number format!")
        #     return render(request, "register.html")
        # ✅ Accept any 7-15 digit number, with or without +, spaces or dashes
        import re
        phone_pattern = r'^[\+]?\d[\d\s\-\(\)]{6,14}$'
        if not re.match(phone_pattern, phone):
            messages.error(request, "Invalid phone number! Enter 7–15 digits.")
            return render(request, "authentication/register.html")


        # Validate country-currency mapping
        country_currency_map = {
            'PK': 'PKR',  # Pakistan
            'IN': 'INR',  # India
            'US': 'USD',  # United States
            'GB': 'GBP',  # United Kingdom
            'CA': 'CAD',  # Canada
            'AU': 'AUD',  # Australia
            'DE': 'EUR',  # Germany
            'FR': 'EUR',  # France
            'JP': 'JPY',  # Japan
            'CN': 'CNY',  # China
            'AE': 'AED',  # UAE
            'SA': 'SAR',  # Saudi Arabia
        }

        if country not in country_currency_map:
            messages.error(request, "Please select a valid country!")
            return render(request, "authentication/register.html")

        expected_currency = country_currency_map[country]
        if currency != expected_currency:
            messages.error(request, f"Currency mismatch! Expected {expected_currency} for selected country.")
            return render(request, "authentication/register.html")

        # Check if username already exists
        if User.objects.filter(username=username).exists():
            messages.error(request, "Username already taken!")
            return render(request, "authentication/register.html")

        # Check if email already exists
        if User.objects.filter(email=email).exists():
            messages.error(request, "Email already registered!")
            return render(request, "authentication/register.html")



        # Check if phone number already exists
        from .models import UserProfile  # Import your UserProfile model
        if UserProfile.objects.filter(phone=phone).exists():
            messages.error(request, "Phone number already registered!")
            return render(request, "authentication/register.html")

        try:
            # Create inactive user
            user = User.objects.create_user(
                username=username,
                email=email,
                password=password,
                first_name=fname,
                last_name=lname,
                is_active=False  # User inactive until verified
            )

            # Create user profile
            UserProfile.objects.create(
                user=user,
                phone=phone,
                country=country,
                currency=currency
            )

            # Create initial user balance
            UserBalance.objects.create(user=user, amount=0)

            # Generate OTP
            otp_code = str(random.randint(100000, 999999))
            OTP.objects.create(user=user, otp_code=otp_code, purpose='verification')

            # Send verification email
            subject = 'Email Verification Code'
            message = f'Your verification code is: {otp_code}\n\nThis code will expire in 15 minutes.'
            send_mail(
                subject,
                message,
                settings.DEFAULT_FROM_EMAIL,
                [email],
                fail_silently=False,
            )

            # Store user ID in session for verification
            request.session['verify_user_id'] = user.id
            messages.success(request, "Registration successful! Please check your email for verification code.")
            return redirect('verify_email')

        except Exception as e:
            messages.error(request, f"Registration failed: {str(e)}")
            return render(request, "authentication/register.html")

    return render(request, "authentication/register.html")




# views.py
def verify_email(request):
    if request.method == 'POST':
        otp_code = request.POST.get('otp', '').strip()
        user_id = request.session.get('verify_user_id')
        
        if not user_id:
            messages.error(request, "Session expired. Please register again.")
            return redirect('registration')
        
        try:
            user = User.objects.get(id=user_id)
            otp_obj = OTP.objects.filter(
                user=user, 
                purpose='verification'
            ).latest('created_at')
            
            if otp_obj.otp_code == otp_code:
                if otp_obj.is_valid():
                    # Activate user
                    user.is_active = True
                    user.save()
                    messages.success(request, "Email verified successfully! You can now login.")
                    del request.session['verify_user_id']
                    return redirect('user_login')
                else:
                    messages.error(request, "OTP has expired. Please request a new one.")
            else:
                messages.error(request, "Invalid OTP code. Please try again.")
                
        except OTP.DoesNotExist:
            messages.error(request, "No OTP found. Please request a new one.")
            
    return render(request, 'authentication/verify_email.html')





# views.py
def forgot_password(request):
    if request.method == 'POST':
        email = request.POST.get('email', '').strip().lower()
        try:
            user = User.objects.get(email=email)
            # Generate OTP
            otp_code = str(random.randint(100000, 999999))
            OTP.objects.create(user=user, otp_code=otp_code, purpose='password_reset')

            # Send reset email
            subject = 'Password Reset Code'
            message = f'Your password reset code is: {otp_code}\n\nThis code will expire in 15 minutes.'
            send_mail(
                subject,
                message,
                settings.DEFAULT_FROM_EMAIL,
                [email],
                fail_silently=False,
            )

            # Store user ID in session
            request.session['reset_user_id'] = user.id
            messages.success(request, "Password reset code sent to your email.")
            return redirect('reset_password')
            
        except User.DoesNotExist:
            messages.error(request, "No account found with that email address.")
    
    return render(request, 'authentication/forgot_password.html')

def reset_password(request):
    user_id = request.session.get('reset_user_id')
    if not user_id:
        messages.error(request, "Session expired. Please start again.")
        return redirect('forgot_password')
    
    if request.method == 'POST':
        otp_code = request.POST.get('otp', '').strip()
        password = request.POST.get('password', '')
        confirm_password = request.POST.get('confirm_password', '')
        
        if password != confirm_password:
            messages.error(request, "Passwords do not match!")
            return render(request, 'authentication/reset_password.html')
        
        try:
            user = User.objects.get(id=user_id)
            otp_obj = OTP.objects.filter(
                user=user, 
                purpose='password_reset'
            ).latest('created_at')
            
            if otp_obj.otp_code == otp_code:
                if otp_obj.is_valid():
                    # Update password
                    user.set_password(password)
                    user.save()
                    messages.success(request, "Password reset successfully! You can now login.")
                    del request.session['reset_user_id']
                    return redirect('user_login')
                else:
                    messages.error(request, "OTP has expired. Please request a new one.")
            else:
                messages.error(request, "Invalid OTP code. Please try again.")
                
        except OTP.DoesNotExist:
            messages.error(request, "No OTP found. Please request a new one.")
            
    return render(request, 'authentication/reset_password.html')

# Now let's fix the user_login function with more robust debugging
# First, make sure you have all these imports at the top of your file
from django.contrib.auth import authenticate, login
from django.core.cache import cache

def user_login(request):
    if request.method == 'POST':
        ip_address = request.META.get('REMOTE_ADDR', '')
        attempt_count = cache.get(f'login_attempts_{ip_address}', 0)

        if attempt_count >= 3:
            messages.error(request, "Too many attempts. Try again in 15 minutes.")
            return render(request, 'authentication/login.html')

        username_or_email = request.POST.get('username', '').strip().lower()
        password = request.POST.get('password', '')
        
        # More detailed debugging
        print(f"Login attempt for: {username_or_email}")
        print(f"Password length: {len(password)}")
        
        # Try to fetch user first to verify existence
        user_obj = None
        if '@' in username_or_email:
            try:
                user_obj = User.objects.get(email=username_or_email)
                username_to_use = user_obj.username
                print(f"Found user by email: {username_to_use}")
            except User.DoesNotExist:
                username_to_use = username_or_email
                print("No user found with this email")
        else:
            try:
                user_obj = User.objects.get(username=username_or_email)
                username_to_use = username_or_email
                print(f"Found user by username: {username_to_use}")
            except User.DoesNotExist:
                username_to_use = username_or_email
                print("No user found with this username")
        
        # Now try to authenticate
        user = authenticate(username=username_to_use, password=password)
        print(f"Authentication result: {'Success' if user else 'Failed'}")

        if user is not None:
            if user.is_active:
                login(request, user)
                cache.delete(f'login_attempts_{ip_address}')
                return redirect('home')
            else:
                # Resend verification email if user is inactive
                try:
                    otp_code = str(random.randint(100000, 999999))
                    OTP.objects.create(user=user, otp_code=otp_code, purpose='verification')
                    
                    subject = 'Email Verification Code'
                    message = f'Your verification code is: {otp_code}\n\nThis code will expire in 15 minutes.'
                    send_mail(
                        subject,
                        message,
                        settings.DEFAULT_FROM_EMAIL,
                        [user.email],
                        fail_silently=False,
                    )
                    
                    request.session['verify_user_id'] = user.id
                    messages.info(request, "Account not activated. A new verification code has been sent.")
                    return redirect('verify_email')
                except Exception as e:
                    messages.error(request, f"Error sending verification email: {str(e)}")
        else:
            cache.set(f'login_attempts_{ip_address}', attempt_count + 1, 900)
            messages.error(request, "Invalid credentials. Please check your username/email and password.")

        return render(request, 'authentication/login.html')

    return render(request, 'authentication/login.html')





from django.contrib.auth import logout
from django.shortcuts import redirect

def user_logout(request):
    logout(request)
    return redirect('user_login')  # Redirect to login page after logout









# views.py
import requests
import json
from django.shortcuts import render
from django.core.cache import cache
from datetime import datetime, timedelta
from django.http import JsonResponse

def home(request):
    """Home page with all modules"""
    context = {
        'crypto_data': get_crypto_prices(),
        'crypto_news': get_crypto_news(),
    }
    return render(request, 'home.html', context)

def get_crypto_prices():
    """Fetch cryptocurrency prices from CoinGecko"""
    try:
        cache_key = 'crypto_prices_data'
        cached_data = cache.get(cache_key)
        
        if cached_data:
            return cached_data
        
        api_url = "https://api.coingecko.com/api/v3/coins/markets"
        params = {
            'vs_currency': 'usd',
            'order': 'market_cap_desc',
            'per_page': 30,
            'page': 1,
            'sparkline': False,
            'price_change_percentage': '1h,24h,7d'
        }
        
        response = requests.get(api_url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        # Format the data
        formatted_data = []
        for coin in data[:10]:  # Limit to top 10
            formatted_data.append({
                'id': coin['id'],
                'name': coin['name'],
                'symbol': coin['symbol'].upper(),
                'current_price': coin['current_price'],
                'market_cap': coin['market_cap'],
                'volume_24h': coin['total_volume'],
                'price_change_24h': coin['price_change_24h'],
                'price_change_percentage_24h': coin['price_change_percentage_24h'],
                'price_change_percentage_7d': coin.get('price_change_percentage_7d_in_currency', 0),
                'image': coin['image'],
                'sparkline': coin.get('sparkline_in_7d', {}).get('price', [])
            })
        
        # Cache for 1 minute
        cache.set(cache_key, formatted_data, 60)
        return formatted_data
        
    except Exception as e:
        print(f"Error fetching crypto prices: {e}")
        return []

# views.py - Updated get_crypto_news function
import requests
import json
from django.core.cache import cache
from datetime import datetime, timedelta

def get_crypto_news():
    """Fetch cryptocurrency news from newsdata.io API"""
    try:
        cache_key = 'crypto_news_data'
        cached_data = cache.get(cache_key)
        
        if cached_data:
            return cached_data
        
        # Your newsdata.io API endpoint
        api_url = "https://newsdata.io/api/1/latest"
        params = {
            'apikey': 'your-news-api-key',  # Replace with your NewsData.io API key
            'q': 'crypto OR cryptocurrency OR bitcoin OR ethereum OR blockchain OR trading',
            'language': 'en',
            'category': 'business,technology',
            'size': 6  # Get 6 articles
        }
        
        response = requests.get(api_url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data.get('status') != 'success':
            raise Exception(f"API returned status: {data.get('status')}")
        
        # Format the data
        formatted_data = []
        articles = data.get('results', [])
        
        # Filter and format articles
        for article in articles[:6]:  # Limit to 6 articles
            # Check if article is crypto-related
            title = article.get('title', '').lower()
            description = article.get('description', '').lower()
            keywords = article.get('keywords', [])
            
            crypto_keywords = ['bitcoin', 'ethereum', 'crypto', 'blockchain', 'trading', 
                             'market', 'exchange', 'wallet', 'mining', 'defi', 'nft']
            
            is_crypto_article = any(
                keyword in title or keyword in description 
                for keyword in crypto_keywords
            )
            
            # If not crypto-related, check keywords
            if not is_crypto_article and keywords:
                is_crypto_article = any(
                    any(crypto_kw in str(kw).lower() for crypto_kw in crypto_keywords)
                    for kw in keywords
                )
            
            # Only include crypto-related articles
            if is_crypto_article:
                # Get image URL or use default
                image_url = article.get('image_url')
                if not image_url or image_url == 'None':
                    # Use appropriate default images based on content
                    if 'bitcoin' in title.lower():
                        image_url = 'https://images.unsplash.com/photo-1516245834210-8e0b8f86d5b6?w=800'
                    elif 'ethereum' in title.lower():
                        image_url = 'https://images.unsplash.com/photo-1621761191319-c6fb62004040?w=800'
                    else:
                        image_url = 'https://images.unsplash.com/photo-1620336655055-bd87c5d1d73f?w=800'
                
                # Determine category
                category = 'Market'
                if 'regulation' in title.lower() or 'law' in title.lower():
                    category = 'Regulation'
                elif 'technology' in title.lower() or 'tech' in title.lower():
                    category = 'Technology'
                elif 'investment' in title.lower() or 'fund' in title.lower():
                    category = 'Investment'
                
                formatted_data.append({
                    'article_id': article.get('article_id', ''),
                    'title': article.get('title', 'No title'),
                    'description': article.get('description', 'No description'),
                    'content': article.get('content', ''),
                    'url': article.get('link', '#'),
                    'image_url': image_url,
                    'source': article.get('source_name', 'Unknown'),
                    'published_at': article.get('pubDate', datetime.now().isoformat()),
                    'category': category,
                    'language': article.get('language', 'en'),
                    'sentiment': article.get('sentiment', 'neutral')
                })
        
        # If no crypto articles found, return sample data
        if not formatted_data:
            formatted_data = get_sample_crypto_news()
        
        # Cache for 15 minutes (900 seconds)
        cache.set(cache_key, formatted_data, 900)
        return formatted_data
        
    except Exception as e:
        print(f"Error fetching crypto news: {e}")
        # Return sample data if API fails
        return get_sample_crypto_news()

def get_sample_crypto_news():
    """Return sample crypto news when API fails"""
    return [
        {
            'article_id': 'sample_1',
            'title': 'Bitcoin Breaks $90,000 Barrier Amid Institutional Adoption',
            'description': 'Bitcoin reaches new all-time high as major financial institutions increase their cryptocurrency holdings.',
            'content': '',
            'url': '#',
            'image_url': 'https://images.unsplash.com/photo-1516245834210-8e0b8f86d5b6?w=800',
            'source': 'CryptoNews',
            'published_at': datetime.now().isoformat(),
            'category': 'Market',
            'language': 'en',
            'sentiment': 'positive'
        },
        {
            'article_id': 'sample_2',
            'title': 'Ethereum 2.0 Upgrade Shows 40% Energy Reduction',
            'description': 'The transition to proof-of-stake consensus mechanism significantly improves network efficiency and sustainability.',
            'content': '',
            'url': '#',
            'image_url': 'https://images.unsplash.com/photo-1621761191319-c6fb62004040?w=800',
            'source': 'Blockchain Daily',
            'published_at': datetime.now().isoformat(),
            'category': 'Technology',
            'language': 'en',
            'sentiment': 'positive'
        },
        {
            'article_id': 'sample_3',
            'title': 'Global Regulators Establish Crypto Framework Guidelines',
            'description': 'International regulatory bodies collaborate to create comprehensive guidelines for digital asset markets.',
            'content': '',
            'url': '#',
            'image_url': 'https://images.unsplash.com/photo-1620336655055-bd87c5d1d73f?w=800',
            'source': 'Financial Times',
            'published_at': datetime.now().isoformat(),
            'category': 'Regulation',
            'language': 'en',
            'sentiment': 'neutral'
        },
        {
            'article_id': 'sample_4',
            'title': 'DeFi Trading Volume Surges 200% in Q4 2024',
            'description': 'Decentralized finance platforms experience unprecedented growth as traders seek alternatives to traditional exchanges.',
            'content': '',
            'url': '#',
            'image_url': 'https://images.unsplash.com/photo-1642790553124-4c56d74c5a65?w=800',
            'source': 'DeFi Pulse',
            'published_at': datetime.now().isoformat(),
            'category': 'DeFi',
            'language': 'en',
            'sentiment': 'positive'
        },
        {
            'article_id': 'sample_5',
            'title': 'Major Bank Launches Crypto Trading Desk for Clients',
            'description': 'Traditional financial institution enters the cryptocurrency market with dedicated trading services.',
            'content': '',
            'url': '#',
            'image_url': 'https://images.unsplash.com/photo-1601597111158-2fceff292cdc?w=800',
            'source': 'Banking Journal',
            'published_at': datetime.now().isoformat(),
            'category': 'Institutional',
            'language': 'en',
            'sentiment': 'positive'
        },
        {
            'article_id': 'sample_6',
            'title': 'NFT Market Sees Recovery with New Gaming Partnerships',
            'description': 'Non-fungible token market rebounds as major gaming companies announce blockchain integrations.',
            'content': '',
            'url': '#',
            'image_url': 'https://images.unsplash.com/photo-1620641788421-7a1c342ea42e?w=800',
            'source': 'NFT Magazine',
            'published_at': datetime.now().isoformat(),
            'category': 'NFT',
            'language': 'en',
            'sentiment': 'positive'
        }
    ]

def refresh_news(request):
    """Force refresh news cache"""
    try:
        # Clear cache
        cache.delete('crypto_news_data')
        
        # Get fresh data
        news_data = get_crypto_news()
        
        return JsonResponse({
            'status': 'success',
            'message': 'News refreshed successfully',
            'count': len(news_data)
        })
    except Exception as e:
        return JsonResponse({
            'status': 'error',
            'message': str(e)
        }, status=500)
    



def get_coin_details(request):
    """API endpoint to get details for a specific coin"""
    coin_id = request.GET.get('coin_id', 'bitcoin')
    
    try:
        api_url = f"https://api.coingecko.com/api/v3/coins/{coin_id}"
        params = {
            'localization': 'false',
            'tickers': 'false',
            'market_data': 'true',
            'community_data': 'false',
            'developer_data': 'false',
            'sparkline': 'false'
        }
        
        response = requests.get(api_url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        coin_details = {
            'name': data['name'],
            'symbol': data['symbol'].upper(),
            'current_price': data['market_data']['current_price']['usd'],
            'market_cap': data['market_data']['market_cap']['usd'],
            'volume_24h': data['market_data']['total_volume']['usd'],
            'high_24h': data['market_data']['high_24h']['usd'],
            'low_24h': data['market_data']['low_24h']['usd'],
            'price_change_24h': data['market_data']['price_change_24h'],
            'price_change_percentage_24h': data['market_data']['price_change_percentage_24h'],
            'market_cap_rank': data['market_cap_rank'],
            'circulating_supply': data['market_data']['circulating_supply'],
            'total_supply': data['market_data']['total_supply'],
            'image': data['image']['large']
        }
        
        return JsonResponse(coin_details)
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)