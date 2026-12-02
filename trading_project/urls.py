"""
URL configuration for trading_project project.

The `urlpatterns` list routes URLs to  For more information please see:
    https://docs.djangoproject.com/en/5.1/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path
from trading_app.views import *
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    path('admin/', admin.site.urls),
    # Authentication URLs
    # path('', index, name='index'),
    # path('register/', register, name='register'),
    # path('login/', user_login, name='login'),
    # path('logout/', user_logout, name='logout'),
    path('home/', home, name='home'),
    path('refresh-news/', refresh_news, name='refresh_news'),
    path('get-coin-details/', get_coin_details, name='get_coin_details'),
   

    path('index/', index, name='index'),
    
    # API endpoints
    path('api/predict/', predict_view, name='predict'),
    path('api/tickers/', get_popular_tickers, name='popular_tickers'),
    path('api/quick-analysis/', get_quick_analysis, name='quick_analysis'),


    path('chat/', chat_view, name='chat_view'),
    path('chat/message/', chat_message, name='chat_message'),
    path('chat/reset/', reset_session, name='reset_session'),
    path('chat/history/', get_history, name='get_history'),


    path('', registration, name='registration'),
    path('login/', user_login, name='user_login'),
    path('verify-email/', verify_email, name='verify_email'),
    path('forgot-password/', forgot_password, name='forgot_password'),
    path('reset-password/', reset_password, name='reset_password'),
    # path('verify-email/<uidb64>/<token>/', verify_email, name='verify_email'),
    path('logout/', user_logout, name='logout'),
]

if settings.DEBUG:
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATIC_ROOT)
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)