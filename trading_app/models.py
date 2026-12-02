



















from django.db import models
from django.utils import timezone

class ChatSession(models.Model):
    """Store chat sessions for users"""
    session_id = models.CharField(max_length=100, unique=True, db_index=True)
    created_at = models.DateTimeField(default=timezone.now)
    last_active = models.DateTimeField(auto_now=True)
    is_new_user = models.BooleanField(default=True)
    user_level = models.CharField(
        max_length=20, 
        choices=[
            ('absolute_beginner', 'Absolute Beginner'),
            ('beginner', 'Beginner'),
            ('intermediate', 'Intermediate'),
            ('advanced', 'Advanced')
        ],
        default='absolute_beginner'
    )
    
    class Meta:
        db_table = 'chat_sessions'
        ordering = ['-last_active']
    
    def __str__(self):
        return f"Session {self.session_id} - {self.user_level}"


class ChatMessage(models.Model):
    """Store individual chat messages"""
    session = models.ForeignKey(ChatSession, on_delete=models.CASCADE, related_name='messages')
    role = models.CharField(
        max_length=10, 
        choices=[
            ('user', 'User'),
            ('assistant', 'Assistant'),
            ('system', 'System')
        ]
    )
    content = models.TextField()
    timestamp = models.DateTimeField(default=timezone.now)
    topic_id = models.CharField(max_length=50, blank=True, null=True)  # Links to dataset topic
    
    class Meta:
        db_table = 'chat_messages'
        ordering = ['timestamp']
    
    def __str__(self):
        return f"{self.role}: {self.content[:50]}..."


class UserProgress(models.Model):
    """Track user's learning progress"""
    session = models.OneToOneField(ChatSession, on_delete=models.CASCADE, related_name='progress')
    topics_covered = models.JSONField(default=list)  # List of topic IDs covered
    questions_asked = models.IntegerField(default=0)
    last_topic = models.CharField(max_length=50, blank=True, null=True)
    completion_percentage = models.FloatField(default=0.0)
    
    class Meta:
        db_table = 'user_progress'
    
    def __str__(self):
        return f"Progress for {self.session.session_id}: {self.completion_percentage}%"












from django.db import models
from django.contrib.auth.models import User
from django.utils import timezone
from decimal import Decimal
from django.db.models.signals import pre_save
from django.dispatch import receiver
from cloudinary.models import CloudinaryField

class UserProfile(models.Model):
    COUNTRY_CHOICES = [
        ('PK', 'Pakistan'),
        ('IN', 'India'),
        ('US', 'United States'),
        ('GB', 'United Kingdom'),
        ('CA', 'Canada'),
        ('AU', 'Australia'),
        ('DE', 'Germany'),
        ('FR', 'France'),
        ('JP', 'Japan'),
        ('CN', 'China'),
        ('AE', 'UAE'),
        ('SA', 'Saudi Arabia'),
    ]
    
    CURRENCY_CHOICES = [
        ('PKR', 'Pakistani Rupee'),
        ('INR', 'Indian Rupee'),
        ('USD', 'US Dollar'),
        ('GBP', 'British Pound'),
        ('CAD', 'Canadian Dollar'),
        ('AUD', 'Australian Dollar'),
        ('EUR', 'Euro'),
        ('JPY', 'Japanese Yen'),
        ('CNY', 'Chinese Yuan'),
        ('AED', 'UAE Dirham'),
        ('SAR', 'Saudi Riyal'),
    ]
    
    user = models.OneToOneField(User, on_delete=models.CASCADE)
    phone = models.CharField(max_length=20, unique=True, null=True, blank=True)
    country = models.CharField(max_length=2, choices=COUNTRY_CHOICES, default='+92')
    currency = models.CharField(max_length=3, choices=CURRENCY_CHOICES, default='PKR')
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    def __str__(self):
        return f"{self.user.username} - {self.get_country_display()}"
    
    def get_country_name(self):
        return self.get_country_display()
    
    def get_currency_name(self):
        return self.get_currency_display()
    
    class Meta:
        db_table = 'user_profile'
        verbose_name = 'User Profile'
        verbose_name_plural = 'User Profiles'

class UserBalance(models.Model):
    user = models.OneToOneField(User, on_delete=models.CASCADE)
    amount = models.DecimalField(max_digits=12, decimal_places=2, default=0)
    last_updated = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.user.username}'s balance: ${self.amount}"

class Coin(models.Model):
    symbol = models.CharField(max_length=10, unique=True)
    name = models.CharField(max_length=50)
    current_price = models.DecimalField(max_digits=12, decimal_places=2)
    last_updated = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.symbol} - {self.name}"








# models.py
import datetime
from django.db import models
from django.conf import settings
from django.utils import timezone
from django.contrib.auth.models import User

class OTP(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    otp_code = models.CharField(max_length=6)
    created_at = models.DateTimeField(auto_now_add=True)
    purpose = models.CharField(max_length=20, choices=[
        ('verification', 'Email Verification'),
        ('password_reset', 'Password Reset')
    ])
    
    def is_valid(self):
        return timezone.now() < self.created_at + datetime.timedelta(minutes=15)