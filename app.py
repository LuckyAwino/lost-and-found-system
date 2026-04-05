import os
import json
import sqlite3
import numpy as np
from datetime import datetime, timedelta
from functools import wraps
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify, send_from_directory, make_response, Response
from flask_bcrypt import Bcrypt
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image as keras_image
from PIL import Image
import cv2
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from collections import defaultdict
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import uuid
import config
from flask_cors import CORS
import firebase_admin
from firebase_admin import credentials, auth, firestore, storage
import paypalrestsdk
import logging
import re
import pickle
import random
import threading
import time
from apscheduler.schedulers.background import BackgroundScheduler
import csv
import io
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, landscape
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas

# Import AI packages
try:
    from ultralytics import YOLO
    print("✓ YOLOv8 (Ultralytics) loaded successfully")
except ImportError:
    YOLO = None
    print("⚠ YOLOv8 not installed")

try:
    import torch
    import torch.nn as nn
    from transformers import CLIPProcessor, CLIPModel, ViTImageProcessor, ViTModel, pipeline
    print("✓ Transformers (CLIP & ViT) loaded successfully")
except ImportError:
    torch = None
    CLIPProcessor = None
    CLIPModel = None
    ViTImageProcessor = None
    ViTModel = None
    pipeline = None
    print("⚠ Transformers not installed")

# Initialize Flask app
app = Flask(__name__)
app.secret_key = config.SECRET_KEY
CORS(app)

# Initialize Bcrypt for password hashing
bcrypt = Bcrypt(app)

# Configure upload folder
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Email configuration
app.config['MAIL_SERVER'] = config.MAIL_SERVER
app.config['MAIL_PORT'] = config.MAIL_PORT
app.config['MAIL_USE_TLS'] = config.MAIL_USE_TLS
app.config['MAIL_USERNAME'] = config.MAIL_USERNAME
app.config['MAIL_PASSWORD'] = config.MAIL_PASSWORD
app.config['MAIL_DEFAULT_SENDER'] = config.MAIL_DEFAULT_SENDER

# Initialize AI models
try:
    img_model = MobileNetV2(weights='imagenet', include_top=True)
    print("✓ MobileNetV2 model loaded successfully")
except Exception as e:
    print(f"⚠ Error loading AI model: {e}")
    img_model = None

try:
    efficientnet_model = EfficientNetB0(weights='imagenet', include_top=True)
    print("✓ EfficientNetB0 model loaded successfully")
except Exception as e:
    print(f"⚠ Error loading EfficientNet model: {e}")
    efficientnet_model = None

try:
    if YOLO:
        yolo_model = YOLO('yolov8n.pt')
        print("✓ YOLOv8 model loaded successfully")
    else:
        yolo_model = None
        print("⚠ YOLOv8 not available")
except Exception as e:
    print(f"⚠ Error loading YOLO model: {e}")
    yolo_model = None

try:
    if torch and CLIPModel:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
        clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        print(f"✓ CLIP model loaded successfully on {device}")
    else:
        clip_model = None
        clip_processor = None
        print("⚠ CLIP model not available")
except Exception as e:
    print(f"⚠ Error loading CLIP model: {e}")
    clip_model = None
    clip_processor = None

try:
    if torch and ViTModel:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        vit_processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
        vit_model = ViTModel.from_pretrained('google/vit-base-patch16-224').to(device)
        print(f"✓ Vision Transformer (ViT) model loaded successfully on {device}")
    else:
        vit_processor = None
        vit_model = None
        print("⚠ Vision Transformer not available")
except Exception as e:
    print(f"⚠ Error loading Vision Transformer: {e}")
    vit_processor = None
    vit_model = None

# Initialize NLP pipeline for semantic search
if pipeline:
    try:
        nlp_pipeline = pipeline("feature-extraction", model="sentence-transformers/all-MiniLM-L6-v2")
        print("✓ NLP pipeline loaded successfully")
    except:
        nlp_pipeline = None
        print("⚠ NLP pipeline not available")
else:
    nlp_pipeline = None

# Color names mapping for OpenCV
COLOR_NAMES = {
    'red': ([0, 100, 100], [10, 255, 255]),
    'orange': ([10, 100, 100], [25, 255, 255]),
    'yellow': ([25, 100, 100], [35, 255, 255]),
    'green': ([35, 100, 100], [85, 255, 255]),
    'blue': ([85, 100, 100], [130, 255, 255]),
    'purple': ([130, 100, 100], [160, 255, 255]),
    'pink': ([160, 100, 100], [180, 255, 255]),
    'black': ([0, 0, 0], [180, 255, 50]),
    'white': ([0, 0, 200], [180, 30, 255]),
    'gray': ([0, 0, 50], [180, 30, 200]),
    'brown': ([0, 50, 50], [30, 255, 150]),
    'silver': ([0, 0, 150], [180, 30, 220]),
    'gold': ([15, 50, 150], [45, 255, 255]),
}

COMMON_BRANDS = [
    # Electronics & Computers
    "Apple", "Samsung", "Google", "Microsoft", "Sony", "LG", "HP", "Dell", "Lenovo",
    "Asus", "Acer", "Toshiba", "Panasonic", "Canon", "Nikon", "GoPro", "Bose",
    "JBL", "Beats", "Sennheiser", "Philips", "Sharp", "Hitachi", "Fujitsu",
    "Alienware", "Razer", "Corsair", "Logitech", "MSI", "Gigabyte", "Intel",
    "AMD", "NVIDIA", "Western Digital", "Seagate", "SanDisk", "Kingston",
    "TP-Link", "Netgear", "Linksys", "D-Link", "Epson", "Brother", "Xerox",
    "Ricoh", "Kyocera", "Olympus", "Fujifilm", "Pentax", "Leica", "Hasselblad",
    "Polaroid", "DJI", "Yi Technology", "Ring", "Nest", "Arlo", "Blink",
    "Sonos", "Harman Kardon", "Marshall", "Bang & Olufsen", "Denon", "Marantz",
    "Pioneer", "Yamaha", "Onkyo", "Klipsch", "Polk Audio", "Audio-Technica",
    "Shure", "AKG", "Blue Microphones", "Rode", "Zoom", "Tascam",
    
    # Smartphones & Mobile
    "Apple iPhone", "Samsung Galaxy", "Google Pixel", "OnePlus", "Xiaomi",
    "Huawei", "Honor", "Oppo", "Vivo", "Realme", "Motorola", "Nokia",
    "BlackBerry", "HTC", "Sony Xperia", "LG Velvet", "ASUS ROG Phone",
    "Razer Phone", "ZTE", "Alcatel", "Kyocera", "CAT", "Doogee", "Ulefone",
    "Fairphone", "Nothing Phone", "Essential", "Redmi", "POCO", "Infinix",
    "Tecno", "Itel", "Micromax", "Lava", "Karbonn", "Spice", "Intex",
    
    # Gaming
    "Sony PlayStation", "Nintendo Switch", "Xbox", "Sega", "Atari",
    "Steam Deck", "PlayStation 5", "PlayStation 4", "Xbox Series X",
    "Xbox One", "Nintendo 3DS", "Nintendo DS", "PlayStation Vita",
    "PlayStation Portable", "Game Boy", "SNES", "Nintendo 64", "GameCube",
    "Wii", "Wii U", "Dreamcast", "TurboGrafx-16", "Neo Geo",
    
    # Clothing & Apparel
    "Nike", "Adidas", "Puma", "Reebok", "Under Armour", "New Balance",
    "Asics", "Brooks", "Saucony", "Mizuno", "Fila", "Champion", "Converse",
    "Vans", "Skechers", "Crocs", "Timberland", "Dr. Martens", "Clarks",
    "UGG", "Merrell", "KEEN", "Salomon", "Hoka One One", "ON Running",
    "Lululemon", "Athleta", "Fabletics", "Gymshark", "Alo Yoga", "Beyond Yoga",
    "Zara", "H&M", "Uniqlo", "Gap", "Old Navy", "Banana Republic", "J.Crew",
    "Ralph Lauren", "Tommy Hilfiger", "Calvin Klein", "Hugo Boss", "Armani",
    "Versace", "Dolce & Gabbana", "Burberry", "Prada", "Gucci", "Louis Vuitton",
    "Chanel", "Hermès", "Fendi", "Givenchy", "Valentino", "Balenciaga",
    "Saint Laurent", "Alexander McQueen", "Bottega Veneta", "Celine",
    
    # Footwear
    "Nike Air Jordan", "Yeezy", "New Balance 990", "Adidas Ultraboost",
    "Vans Old Skool", "Converse Chuck Taylor", "Dr. Martens 1460",
    "Timberland Boots", "UGG Boots", "Crocs Clogs", "Birkenstock",
    
    # Outdoor & Sportswear
    "North Face", "Patagonia", "Columbia", "Marmot", "Mountain Hardwear",
    "Arc'teryx", "Black Diamond", "Prana", "REI", "Eddie Bauer", "LL Bean",
    "Carhartt", "Dickies", "Wrangler", "Levi's", "Dockers", "The Gap",
    
    # Luxury Fashion
    "Gucci", "Louis Vuitton", "Prada", "Chanel", "Hermès", "Dior", "Fendi",
    "Burberry", "Balenciaga", "Saint Laurent", "Celine", "Givenchy",
    "Valentino", "Versace", "Armani", "Dolce & Gabbana", "Bottega Veneta",
    "Loewe", "Bvlgari", "Tiffany & Co.", "Cartier", "Van Cleef & Arpels",
    
    # Eyewear
    "Ray-Ban", "Oakley", "Fossil", "Maui Jim", "Costa Del Mar", "Persol",
    "Warby Parker", "Tom Ford", "Prada", "Gucci", "Versace", "Armani",
    "Bvlgari", "Dior", "Chanel", "Burberry", "Ray-Ban", "Oakley", "Carrera",
    "Police", "Polaroid Eyewear", "Dragon", "Spy", "Von Zipper", "Electric",
    
    # Watches
    "Casio", "Rolex", "Swatch", "Seiko", "Citizen", "Timex", "Omega",
    "Tag Heuer", "Breitling", "Panerai", "IWC", "Audemars Piguet",
    "Patek Philippe", "Vacheron Constantin", "Jaeger-LeCoultre", "Cartier",
    "Tudor", "Hublot", "Richard Mille", "Bell & Ross", "Oris", "Hamilton",
    "Tissot", "Longines", "Rado", "Mido", "Certina", "Bulova", "Fossil",
    "Skagen", "Michael Kors", "DKNY", "Armani Exchange", "Guess", "Diesel",
    "G-Shock", "Baby-G", "Pro Trek", "Edifice", "Oceanus",
    
    # Jewelry
    "Tiffany & Co.", "Cartier", "Bvlgari", "Van Cleef & Arpels", "Boucheron",
    "Chopard", "Piaget", "Harry Winston", "Graff", "Mikimoto", "Pandora",
    "Swarovski", "Alex and Ani", "Kendra Scott", "David Yurman",
    
    # Home Appliances
    "Dyson", "Shark", "Ninja", "KitchenAid", "Breville", "Cuisinart",
    "Hamilton Beach", "Oster", "Black+Decker", "De'Longhi", "Keurig",
    "Nespresso", "Mr. Coffee", "Braun", "Philips", "Panasonic", "Sharp",
    "LG", "Samsung", "GE", "Whirlpool", "Maytag", "Frigidaire", "Bosch",
    "Miele", "Thermador", "Viking", "Sub-Zero", "Wolf", "Jenn-Air",
    "KitchenAid", "SMEG", "Magic Chef", "Danby", "Avanti",
    
    # Furniture & Home Decor
    "IKEA", "Ashley Furniture", "Rooms To Go", "Raymour & Flanigan",
    "Ethan Allen", "Herman Miller", "Steelcase", "Haworth", "Knoll",
    "West Elm", "Pottery Barn", "Crate & Barrel", "Williams Sonoma",
    "Restoration Hardware", "Arhaus", "La-Z-Boy", "Bassett", "Bernhardt",
    "Henredon", "Baker", "Century Furniture", "Hickory Chair", "Drexel",
    
    # Tools & Hardware
    "DeWalt", "Makita", "Milwaukee", "Bosch", "Ryobi", "Ridgid", "Craftsman",
    "Stanley", "Black+Decker", "Skil", "Porter-Cable", "Delta", "Jet",
    "Powermatic", "Grizzly", "Shop-Vac", "Husky", "Kobalt", "Hart",
    
    # Automotive
    "Toyota", "Honda", "Ford", "Chevrolet", "Nissan", "BMW", "Mercedes-Benz",
    "Audi", "Volkswagen", "Porsche", "Ferrari", "Lamborghini", "Maserati",
    "Bentley", "Rolls-Royce", "Aston Martin", "McLaren", "Bugatti",
    "Koenigsegg", "Pagani", "Tesla", "Rivian", "Lucid", "Polestar",
    "Volvo", "Jaguar", "Land Rover", "Mazda", "Subaru", "Mitsubishi",
    "Suzuki", "Isuzu", "Fiat", "Alfa Romeo", "Chrysler", "Dodge", "Jeep",
    "Ram", "GMC", "Buick", "Cadillac", "Lincoln", "Acura", "Lexus",
    "Infiniti", "Genesis", "MINI", "Smart", "Kia", "Hyundai",
    
    # Motorcycles
    "Harley-Davidson", "Honda", "Yamaha", "Kawasaki", "Suzuki", "Ducati",
    "BMW Motorrad", "Triumph", "KTM", "Aprilia", "Moto Guzzi", "Royal Enfield",
    "Indian Motorcycle", "Victory", "Can-Am", "Polaris", "Zero Motorcycles",
    "LiveWire", "Energica", "Lightning", "Arc Vector",
    
    # Bicycles
    "Trek", "Giant", "Specialized", "Cannondale", "Scott", "Bianchi",
    "Cervelo", "Pinarello", "Colnago", "BMC", "Merida", "Cube", "Raleigh",
    "Schwinn", "Huffy", "Mongoose", "Diamondback", "Fuji", "Kona", "Santa Cruz",
    "Yeti", "Pivot", "Intense", "Norco", "Rocky Mountain", "Devinci",
    
    # Beauty & Cosmetics
    "L'Oréal", "Maybelline", "CoverGirl", "Revlon", "Estée Lauder",
    "Clinique", "MAC", "Bobbi Brown", "La Mer", "Kiehl's", "Shiseido",
    "SK-II", "Lancôme", "Giorgio Armani Beauty", "YSL Beauty", "Dior Beauty",
    "Chanel Beauty", "Gucci Beauty", "Tom Ford Beauty", "Charlotte Tilbury",
    "Pat McGrath Labs", "Fenty Beauty", "Kylie Cosmetics", "KKW Beauty",
    "Rare Beauty", "Rhode", "Glossier", "Milk Makeup", "Ilia", "Tower 28",
    "Merit", "Saie", "Rose Inc.", "Jones Road", "Westman Atelier",
    
    # Skincare
    "CeraVe", "La Roche-Posay", "Neutrogena", "Olay", "Cetaphil",
    "Aveeno", "Eucerin", "Aquaphor", "Kiehl's", "SkinCeuticals", "Drunk Elephant",
    "The Ordinary", "Paula's Choice", "Sunday Riley", "Tatcha", "Summer Fridays",
    "Glow Recipe", "Kinship", "Biossance", "Herbivore", "Youth to the People",
    
    # Fragrance
    "Chanel No.5", "Dior Sauvage", "Bleu de Chanel", "Acqua di Gio",
    "Creed Aventus", "Tom Ford Tobacco Vanille", "Le Labo Santal 33",
    "Jo Malone", "Byredo", "Diptyque", "Frederic Malle", "Kilian",
    "Maison Francis Kurkdjian", "Roja Parfums", "Xerjoff", "Amouage",
    
    # Hair Care
    "Olaplex", "Kérastase", "Moroccanoil", "Bumble and Bumble", "Aveda",
    "Redken", "Matrix", "L'Oréal Professionnel", "Wella", "Schwarzkopf",
    "Paul Mitchell", "TIGI", "Bed Head", "Drybar", "Amika", "Living Proof",
    "Oribe", "Christophe Robin", "R+Co", "Virtue", "Crown Affair",
    
    # Food & Beverage
    "Coca-Cola", "Pepsi", "Nestlé", "Unilever", "Kraft Heinz", "Mondelez",
    "Mars", "Ferrero", "Hershey's", "Cadbury", "Lindt", "Godiva", "Ghirardelli",
    "Toblerone", "Ferrero Rocher", "M&M's", "Snickers", "Twix", "Milky Way",
    "Starbucks", "Dunkin'", "Tim Hortons", "Costa Coffee", "Peet's Coffee",
    "Lavazza", "Illy", "Nespresso", "Keurig", "Folgers", "Maxwell House",
    "McDonald's", "Burger King", "Wendy's", "KFC", "Taco Bell", "Pizza Hut",
    "Domino's", "Papa John's", "Little Caesars", "Subway", "Chipotle",
    "Panera Bread", "Olive Garden", "Red Lobster", "Outback Steakhouse",
    
    # Beverages
    "Coca-Cola", "Pepsi", "Dr Pepper", "Mountain Dew", "Sprite", "Fanta",
    "7-Up", "Canada Dry", "Schweppes", "Perrier", "San Pellegrino",
    "Evian", "Fiji Water", "Voss", "Essentia", "Smartwater", "Gatorade",
    "Powerade", "BodyArmor", "Vitaminwater", "Monster Energy", "Red Bull",
    "Rockstar Energy", "Bang Energy", "Celsius", "Reign", "Ghost",
    
    # Alcoholic Beverages
    "Budweiser", "Bud Light", "Miller", "Coors", "Corona", "Heineken",
    "Guinness", "Stella Artois", "Modelo", "Pacifico", "Samuel Adams",
    "Sierra Nevada", "Dogfish Head", "Goose Island", "Ballast Point",
    "Jack Daniel's", "Jim Beam", "Johnnie Walker", "Jameson", "Bacardi",
    "Captain Morgan", "Smirnoff", "Absolut", "Grey Goose", "Belvedere",
    "Hennessy", "Rémy Martin", "Courvoisier", "Martell", "Patrón",
    "Don Julio", "Jose Cuervo", "Casamigos", "Avión", "1800 Tequila",
    "Tanqueray", "Beefeater", "Hendrick's", "Bombay Sapphire", "The Botanist",
    
    # Pet Products
    "Purina", "Hill's Science Diet", "Royal Canin", "Blue Buffalo",
    "Iams", "Eukanuba", "Pedigree", "Whiskas", "Friskies", "Fancy Feast",
    "Taste of the Wild", "Orijen", "Acana", "Wellness", "Merrick",
    "Nutro", "Diamond", "Victor", "Fromm", "Zignature", "Farmina",
    "PetSmart", "Petco", "Chewy", "Pet Supplies Plus", "BarkBox",
    "Kong", "Nylabone", "Chuckit!", "Outward Hound", "West Paw",
    
    # Toys
    "LEGO", "Mega Bloks", "Playmobil", "Fisher-Price", "Mattel", "Hasbro",
    "Barbie", "Hot Wheels", "Matchbox", "Tonka", "Little Tikes", "Step2",
    "Radio Flyer", "Melissa & Doug", "VTech", "LeapFrog", "Spin Master",
    "Nerf", "Play-Doh", "Monopoly", "Rubik's Cube", "Slinky", "Etch A Sketch",
    "Easy-Bake Oven", "Mr. Potato Head", "G.I. Joe", "Transformers",
    
    # Video Games & Entertainment
    "Nintendo", "Sony", "Microsoft", "Sega", "Capcom", "Square Enix",
    "Bandai Namco", "Konami", "Ubisoft", "Electronic Arts", "Activision",
    "Blizzard", "Bethesda", "Rockstar Games", "Take-Two Interactive",
    "2K Games", "Epic Games", "Valve", "CD Projekt Red", "FromSoftware",
    "PlatinumGames", "Insomniac Games", "Naughty Dog", "Santa Monica Studio",
    "Guerrilla Games", "Sucker Punch", "Bungie", "Respawn", "DICE",
    
    # Streaming Services
    "Netflix", "Hulu", "Disney+", "HBO Max", "Peacock", "Paramount+",
    "Apple TV+", "Amazon Prime Video", "YouTube TV", "Sling TV", "FuboTV",
    "Crunchyroll", "Funimation", "HIDIVE", "VRV", "Twitch", "YouTube",
    "Spotify", "Apple Music", "Amazon Music", "Tidal", "Deezer", "Pandora",
    "SoundCloud", "Bandcamp", "Qobuz", "Napster", "iHeartRadio",
    
    # Social Media
    "Facebook", "Instagram", "Twitter", "TikTok", "Snapchat", "LinkedIn",
    "Pinterest", "Reddit", "Tumblr", "Twitch", "Discord", "Telegram",
    "Signal", "WhatsApp", "Messenger", "WeChat", "LINE", "Viber",
    "KakaoTalk", "QQ", "Weibo", "VK", "Mastodon", "Truth Social",
    
    # Tech Companies
    "Google", "Apple", "Microsoft", "Amazon", "Meta", "Netflix",
    "Alphabet", "Oracle", "IBM", "Intel", "NVIDIA", "AMD", "Qualcomm",
    "Broadcom", "Texas Instruments", "Micron", "Analog Devices",
    "Adobe", "Salesforce", "SAP", "VMware", "Red Hat", "Canonical",
    "Mozilla", "Wikipedia", "GitHub", "Stack Overflow", "Atlassian",
    "Slack", "Zoom", "DocuSign", "Dropbox", "Box", "Evernote",
    
    # Internet Services
    "Google Search", "Gmail", "Google Drive", "Google Maps", "YouTube",
    "Google Photos", "Google Chrome", "Android", "iOS", "macOS",
    "Windows", "Linux", "Ubuntu", "Fedora", "Debian", "Red Hat",
    "AWS", "Azure", "Google Cloud", "Cloudflare", "Akamai", "Fastly",
    "GoDaddy", "Namecheap", "HostGator", "Bluehost", "SiteGround",
    
    # Financial Services
    "Visa", "Mastercard", "American Express", "Discover", "PayPal",
    "Venmo", "Cash App", "Zelle", "Stripe", "Square", "Chime",
    "Robinhood", "E*TRADE", "TD Ameritrade", "Charles Schwab",
    "Fidelity", "Vanguard", "BlackRock", "Goldman Sachs", "Morgan Stanley",
    "JPMorgan Chase", "Bank of America", "Wells Fargo", "Citibank",
    "Capital One", "Ally Bank", "SoFi", "Marcus by Goldman Sachs",
    
    # Airlines
    "Delta", "United", "American Airlines", "Southwest", "JetBlue",
    "Spirit", "Frontier", "Allegiant", "Hawaiian Airlines", "Alaska Airlines",
    "British Airways", "Lufthansa", "Air France", "KLM", "Emirates",
    "Qatar Airways", "Singapore Airlines", "Cathay Pacific", "Japan Airlines",
    "ANA", "Korean Air", "Qantas", "Virgin Atlantic", "Virgin Australia",
    "Ryanair", "EasyJet", "Wizz Air", "AirAsia", "IndiGo", "SpiceJet",
    
    # Hotels
    "Marriott", "Hilton", "Hyatt", "IHG", "Wyndham", "Choice Hotels",
    "Best Western", "Accor", "Four Seasons", "Ritz-Carlton", "St. Regis",
    "W Hotels", "Westin", "Sheraton", "Le Méridien", "Renaissance",
    "JW Marriott", "The Luxury Collection", "Bulgari Hotels", "Cheval Blanc",
    "Mandarin Oriental", "Peninsula", "Rosewood", "Oetker Collection",
    "Belmond", "Aman", "Six Senses", "One&Only", "Soneva", "Como",
    
    # Car Rental
    "Hertz", "Avis", "Budget", "Enterprise", "National", "Alamo",
    "Thrifty", "Dollar", "Sixt", "Europcar", "Zipcar", "Turo",
    
    # Ride Sharing
    "Uber", "Lyft", "DidI", "Grab", "Gojek", "Ola", "Bolt", "Via",
    
    # Food Delivery
    "DoorDash", "Uber Eats", "Grubhub", "Postmates", "Caviar",
    "Seamless", "Deliveroo", "Just Eat", "Takeaway", "Zomato", "Swiggy",
    
    # E-commerce
    "Amazon", "Walmart", "Target", "Costco", "Sam's Club", "BJ's",
    "eBay", "Etsy", "Wish", "Alibaba", "AliExpress", "JD.com",
    "Rakuten", "Zalando", "ASOS", "Farfetch", "Net-a-Porter", "Mr Porter",
    "Ssense", "MatchesFashion", "Mytheresa", "LuisaViaRoma", "Moda Operandi",
    "Shopify", "BigCommerce", "Wix", "Squarespace", "Weebly",
    
    # Department Stores
    "Macy's", "Nordstrom", "Bloomingdale's", "Saks Fifth Avenue",
    "Neiman Marcus", "Bergdorf Goodman", "Barneys New York", "Harrods",
    "Selfridges", "Harvey Nichols", "Liberty London", "Galeries Lafayette",
    "El Corte Inglés", "KaDeWe", "Karstadt", "Hudson's Bay", "David Jones",
    
    # Grocery Stores
    "Kroger", "Safeway", "Albertsons", "Vons", "Pavilions", "Randalls",
    "Tom Thumb", "Acme", "Shaw's", "Star Market", "Jewel-Osco",
    "Hy-Vee", "Meijer", "HEB", "Publix", "Wegmans", "Giant Eagle",
    "Food Lion", "Harris Teeter", "Stop & Shop", "King Soopers",
    "Fred Meyer", "QFC", "Ralphs", "Food 4 Less", "WinCo", "Aldi",
    "Lidl", "Trader Joe's", "Whole Foods", "Sprouts", "Fresh Market",
    "The Butcher's Market", "Bristol Farms", "Gelson's", "Stew Leonard's",
    
    # Fast Food
    "McDonald's", "Burger King", "Wendy's", "KFC", "Taco Bell",
    "Pizza Hut", "Domino's", "Papa John's", "Little Caesars", "Subway",
    "Chipotle", "Qdoba", "Moe's", "Panera Bread", "Starbucks",
    "Dunkin'", "Tim Hortons", "Coffee Bean & Tea Leaf", "Peet's Coffee",
    "Dutch Bros", "Caribou Coffee", "Einstein Bros", "Au Bon Pain",
    "Pret a Manger", "Jamba Juice", "Smoothie King", "Tropical Smoothie",
    
    # Fast Casual
    "Five Guys", "In-N-Out Burger", "Whataburger", "Sonic Drive-In",
    "A&W", "Dairy Queen", "Arby's", "Jack in the Box", "Carl's Jr.",
    "Hardee's", "White Castle", "Krystal", "Checkers", "Rally's",
    "Popeyes", "Church's Chicken", "Bojangles", "Raising Cane's",
    "Zaxby's", "Chick-fil-A", "Culver's", "Freddy's", "Steak 'n Shake",
    
    # Casual Dining
    "Olive Garden", "Red Lobster", "LongHorn Steakhouse", "Outback Steakhouse",
    "Texas Roadhouse", "Logan's Roadhouse", "Chili's", "Applebee's",
    "TGI Fridays", "Ruby Tuesday", "O'Charley's", "Cracker Barrel",
    "Denny's", "IHOP", "Waffle House", "Huddle House", "Perkins",
    "Bob Evans", "Golden Corral", "Buffet", "Ponderosa", "Bonanza",
    
    # Coffee & Tea
    "Starbucks", "Dunkin'", "Tim Hortons", "Peet's Coffee", "Caribou Coffee",
    "Coffee Bean & Tea Leaf", "Dutch Bros", "Intelligentsia", "Blue Bottle",
    "La Colombe", "Stumptown", "Counter Culture", "Philz Coffee",
    "Biggby Coffee", "Scooter's Coffee", "Dunn Brothers", "Cafe Bustelo",
    
    # Fitness & Wellness
    "Peloton", "Mirror", "Tonal", "NordicTrack", "Bowflex", "ProForm",
    "Schwinn", "Nautilus", "Octane", "Life Fitness", "Precor",
    "TrueForm", "Assault Fitness", "Rogue Fitness", "Rep Fitness",
    "Titan Fitness", "Fringe Sport", "Again Faster", "Eleiko", "Werksan",
    "Planet Fitness", "LA Fitness", "24 Hour Fitness", "Gold's Gym",
    "Equinox", "SoulCycle", "Barry's", "OrangeTheory", "F45", "CrossFit",
    
    # Mattresses
    "Tempur-Pedic", "Sleep Number", "Purple", "Casper", "Leesa",
    "Tuft & Needle", "Nectar", "Saatva", "Helix", "Brooklyn Bedding",
    "Bear", "Birch", "Avocado", "Amerisleep", "Loom & Leaf", "WinkBeds",
    
    # Baby Products
    "Pampers", "Huggies", "Luvs", "Seventh Generation", "Honest Company",
    "Babyganics", "Burt's Bees Baby", "Johnson's", "Aveeno Baby",
    "Mustela", "Weleda", "Earth Mama", "Ergobaby", "BabyBjörn",
    "Graco", "Chicco", "Britax", "UPPAbaby", "Bugaboo", "Nuna",
    "Stokke", "4moms", "Munchkin", "Boon", "Fisher-Price",
    
    # Cleaning Products
    "Clorox", "Lysol", "Mr. Clean", "Pine-Sol", "Fabuloso", "409",
    "Fantastik", "Windex", "Scrub Daddy", "Scrub Mommy", "Dawn",
    "Cascade", "Finish", "Tide", "Gain", "Downey", "Bounce", "Febreze",
    "Swiffer", "Pledge", "Murphy's Oil Soap", "Bar Keepers Friend",
    
    # Office Supplies
    "Staples", "Office Depot", "OfficeMax", "Paper Mate", "Sharpie",
    "Bic", "Pilot", "Uni-ball", "Pentel", "Stabilo", "Faber-Castell",
    "Crayola", "Prismacolor", "Moleskine", "Rhodia", "Leuchtturm1917",
    "Post-it", "Avery", "Dymo", "Brother P-touch", "3M", "Scotch",
    "Fellowes", "Swingline", "ACCO", "Wilson Jones", "Cardinal",
    
    # Stationery
    "Moleskine", "Leuchtturm1917", "Rhodia", "Kartasi", "Clairefontaine",
    "Midori", "Traveler's Company", "Hobonichi", "Kokuyo", "Maruman",
    "Apica", "Life", "Mnemosyne", "Rite in the Rain", "Field Notes",
    "Baron Fig", "Archer & Olive", "Lemome", "Dingbats", "Nuuna",
    
    # Art Supplies
    "Faber-Castell", "Staedtler", "Prismacolor", "Copic", "Ohuhu",
    "Winsor & Newton", "Liquitex", "Golden", "Grumbacher", "Holbein",
    "Daniel Smith", "M. Graham", "Schmincke", "Rembrandt", "Van Gogh",
    "Caran d'Ache", "Derwent", "Conte", "Sennelier", "Strathmore",
    "Canson", "Arches", "Fabriano", "Hahnemühle", "Stonehenge",
    
    # Musical Instruments
    "Fender", "Gibson", "Martin", "Taylor", "Ibanez", "PRS", "ESP",
    "Jackson", "Charvel", "B.C. Rich", "Dean", "Gretsch", "Rickenbacker",
    "Epiphone", "Squier", "Yamaha", "Kawai", "Roland", "Korg",
    "Nord", "Moog", "Dave Smith", "Sequential", "Arturia", "Novation",
    "Akai", "M-Audio", "Native Instruments", "Ableton", "Steinberg",
    "Shure", "Sennheiser", "AKG", "Audio-Technica", "Rode", "Blue",
    "Neumann", "Telefunken", "Manley", "Universal Audio", "Apogee",
    "Focusrite", "Presonus", "RME", "MOTU", "Antelope Audio",
    
    # Books & Publishing
    "Penguin Random House", "HarperCollins", "Simon & Schuster",
    "Hachette", "Macmillan", "Scholastic", "Pearson", "McGraw-Hill",
    "Wiley", "Elsevier", "Springer", "Taylor & Francis", "SAGE",
    "Cambridge University Press", "Oxford University Press",
    "The New York Times", "The Washington Post", "The Wall Street Journal",
    "The Guardian", "The Economist", "Time Magazine", "Newsweek",
    "Forbes", "Bloomberg", "Reuters", "Associated Press", "BBC News",
    "CNN", "Fox News", "MSNBC", "NPR", "PBS", "Al Jazeera",
    
    # Educational Institutions
    "Harvard University", "Stanford University", "MIT", "Yale University",
    "Princeton University", "Columbia University", "University of Chicago",
    "University of Pennsylvania", "Caltech", "Johns Hopkins University",
    "Northwestern University", "Duke University", "Dartmouth College",
    "Brown University", "Cornell University", "University of Oxford",
    "University of Cambridge", "Imperial College London", "UCL",
    "London School of Economics", "ETH Zurich", "EPFL", "University of Toronto",
    "University of British Columbia", "McGill University", "University of Tokyo",
    "National University of Singapore", "Peking University", "Tsinghua University",
    
    # Non-Profit Organizations
    "American Red Cross", "United Way", "Salvation Army", "Goodwill",
    "Habitat for Humanity", "Doctors Without Borders", "Oxfam",
    "Save the Children", "UNICEF", "World Vision", "CARE", "Plan International",
    "Amnesty International", "Human Rights Watch", "ACLU", "NAACP",
    "Southern Poverty Law Center", "Electronic Frontier Foundation",
    "Wikimedia Foundation", "Mozilla Foundation", "Linux Foundation",
    "Apache Foundation", "Python Software Foundation", "Raspberry Pi Foundation",
    
    # Government Agencies
    "NASA", "NSA", "CIA", "FBI", "Homeland Security", "Department of Defense",
    "State Department", "Treasury Department", "Justice Department",
    "Interior Department", "Agriculture Department", "Commerce Department",
    "Labor Department", "Health and Human Services", "Housing and Urban Development",
    "Transportation Department", "Energy Department", "Education Department",
    "Veterans Affairs", "Environmental Protection Agency", "FDA", "CDC",
    "NIH", "NSF", "NOAA", "USGS", "Smithsonian", "National Park Service",
    
    # Sports Teams - NFL
    "Dallas Cowboys", "New England Patriots", "Pittsburgh Steelers",
    "San Francisco 49ers", "Green Bay Packers", "Chicago Bears",
    "New York Giants", "Las Vegas Raiders", "Miami Dolphins", "Washington Commanders",
    "Kansas City Chiefs", "Buffalo Bills", "Baltimore Ravens", "Cincinnati Bengals",
    "Cleveland Browns", "Denver Broncos", "Houston Texans", "Indianapolis Colts",
    "Jacksonville Jaguars", "Tennessee Titans", "Atlanta Falcons", "Carolina Panthers",
    "New Orleans Saints", "Tampa Bay Buccaneers", "Arizona Cardinals",
    "Los Angeles Rams", "Seattle Seahawks", "Philadelphia Eagles",
    "Detroit Lions", "Minnesota Vikings", "Los Angeles Chargers", "New York Jets",
    
    # Sports Teams - NBA
    "Los Angeles Lakers", "Boston Celtics", "Chicago Bulls",
    "Golden State Warriors", "Miami Heat", "New York Knicks",
    "Philadelphia 76ers", "Toronto Raptors", "Brooklyn Nets",
    "Milwaukee Bucks", "Dallas Mavericks", "Houston Rockets",
    "San Antonio Spurs", "Phoenix Suns", "Denver Nuggets",
    "Portland Trail Blazers", "Utah Jazz", "Oklahoma City Thunder",
    "Memphis Grizzlies", "New Orleans Pelicans", "Minnesota Timberwolves",
    "Atlanta Hawks", "Charlotte Hornets", "Orlando Magic",
    "Indiana Pacers", "Cleveland Cavaliers", "Detroit Pistons",
    "Washington Wizards", "Sacramento Kings", "LA Clippers",
    
    # Sports Teams - MLB
    "New York Yankees", "Boston Red Sox", "Chicago Cubs",
    "Los Angeles Dodgers", "San Francisco Giants", "St. Louis Cardinals",
    "Atlanta Braves", "Houston Astros", "Philadelphia Phillies",
    "New York Mets", "Detroit Tigers", "Cincinnati Reds",
    "Pittsburgh Pirates", "Oakland Athletics", "Texas Rangers",
    "Seattle Mariners", "Minnesota Twins", "Kansas City Royals",
    "Cleveland Guardians", "Chicago White Sox", "Miami Marlins",
    "Washington Nationals", "Baltimore Orioles", "Tampa Bay Rays",
    "Toronto Blue Jays", "Colorado Rockies", "Arizona Diamondbacks",
    "San Diego Padres", "Milwaukee Brewers", "Los Angeles Angels",
    
    # Sports Teams - NHL
    "Montreal Canadiens", "Toronto Maple Leafs", "Boston Bruins",
    "Chicago Blackhawks", "Detroit Red Wings", "New York Rangers",
    "Philadelphia Flyers", "Pittsburgh Penguins", "Los Angeles Kings",
    "Edmonton Oilers", "Calgary Flames", "Vancouver Canucks",
    "St. Louis Blues", "Dallas Stars", "Colorado Avalanche",
    "Minnesota Wild", "Winnipeg Jets", "Nashville Predators",
    "San Jose Sharks", "Anaheim Ducks", "Vegas Golden Knights",
    "Seattle Kraken", "Arizona Coyotes", "Buffalo Sabres",
    "Carolina Hurricanes", "Columbus Blue Jackets", "New Jersey Devils",
    "New York Islanders", "Ottawa Senators", "Tampa Bay Lightning",
    "Florida Panthers", "Washington Capitals",
    
    # Sports Teams - Soccer
    "Real Madrid", "Barcelona", "Manchester United", "Liverpool",
    "Bayern Munich", "Juventus", "AC Milan", "Inter Milan",
    "Paris Saint-Germain", "Chelsea", "Arsenal", "Manchester City",
    "Tottenham Hotspur", "Borussia Dortmund", "Atletico Madrid",
    "Ajax", "Porto", "Benfica", "Sporting CP", "Celtic", "Rangers",
    "Galatasaray", "Fenerbahce", "Besiktas", "Zenit", "CSKA Moscow",
    "Spartak Moscow", "Dynamo Kiev", "Shakhtar Donetsk", "Red Star Belgrade",
    "Partizan", "Dinamo Zagreb", "Hajduk Split", "Slavia Prague",
    "Sparta Prague", "Legia Warsaw", "Lech Poznan", "Steaua Bucharest",
    "Dinamo Bucharest", "Rapid Bucharest", "AEK Athens", "Olympiacos",
    "Panathinaikos", "PAOK", "FC Basel", "Young Boys", "Anderlecht",
    "Club Brugge", "Standard Liege", "PSV Eindhoven", "Feyenoord",
    "AZ Alkmaar", "FC Copenhagen", "Malmo FF", "AIK", "Djurgarden",
    "Hammarby", "Rosenborg", "Molde", "Bodo/Glimt", "HJK Helsinki",
    
    # Fashion Designers
    "Coco Chanel", "Christian Dior", "Yves Saint Laurent", "Giorgio Armani",
    "Gianni Versace", "Donatella Versace", "Ralph Lauren", "Calvin Klein",
    "Tommy Hilfiger", "Michael Kors", "Marc Jacobs", "Alexander Wang",
    "Vera Wang", "Jason Wu", "Zac Posen", "Christian Louboutin",
    "Jimmy Choo", "Manolo Blahnik", "Salvatore Ferragamo", "Stuart Weitzman",
    "Kate Spade", "Tory Burch", "Diane von Furstenberg", "Donna Karan",
    "Betsey Johnson", "Anna Sui", "Vivienne Westwood", "John Galliano",
    "Alexander McQueen", "Stella McCartney", "Phoebe Philo", "Hedi Slimane",
    "Tom Ford", "Riccardo Tisci", "Olivier Rousteing", "Demna Gvasalia",
    "Virgil Abloh", "Kim Jones", "Matthew Williams", "Daniel Lee",
    
    # Celebrity Brands
    "Fenty Beauty", "Savage X Fenty", "Good American", "Kylie Cosmetics",
    "Kylie Skin", "SKIMS", "KKW Beauty", "KKW Fragrance", "Yeezy",
    "Donda", "Cactus Plant Flea Market", "Human Made", "Billionaire Boys Club",
    "Icecream", "Pyrex Vision", "Off-White", "Heron Preston", "A Cold Wall",
    "Pleasures", "Brain Dead", "Rhude", "Amiri", "Fear of God", "Essentials",
    "Aimé Leon Dore", "Kith", "Palace", "Supreme", "Stussy", "Bape",
    "Neighborhood", "Wtaps", "Visvim", "Sacai", "Undercover", "Junya Watanabe",
    "Comme des Garçons", "Yohji Yamamoto", "Issey Miyake", "Kenzo",
    
    # Food Brands
    "Kellogg's", "General Mills", "Post", "Quaker Oats", "Cheerios",
    "Frosted Flakes", "Froot Loops", "Lucky Charms", "Cocoa Puffs",
    "Count Chocula", "Franken Berry", "Boo Berry", "Fruity Pebbles",
    "Cocoa Pebbles", "Rice Krispies", "Corn Flakes", "Special K",
    "Raisin Bran", "Fiber One", "Nature Valley", "Chex Mix", "Cheez-It",
    "Goldfish", "Pepperidge Farm", "Arnold", "Oroweat", "Wonder Bread",
    "Sara Lee", "Entenmann's", "Hostess", "Little Debbie", "Tastykake",
    "Drake's", "Mrs. Fields", "Famous Amos", "Keebler", "Nabisco",
    "Oreo", "Chips Ahoy!", "Fig Newtons", "Nilla Wafers", "Nutter Butter",
    "Ritz Crackers", "Wheat Thins", "Triscuit", "Premium Crackers",
    "Club Crackers", "Town House", "Keebler Club", "Pringles",
    "Lay's", "Doritos", "Cheetos", "Tostitos", "Fritos", "Sun Chips",
    "Ruffles", "Kettle Brand", "Cape Cod", "Terra", "Popchips",
    "SkinnyPop", "Boomchickapop", "Smartfood", "Cheese Balls",
    "Cheese Puffs", "Pirate's Booty", "Veggie Straws", "Veggie Chips",
    
    # Beverage Brands
    "Gatorade", "Powerade", "BodyArmor", "Vitaminwater", "Smartwater",
    "Core Water", "Essentia", "Fiji", "Voss", "Evian", "Perrier",
    "San Pellegrino", "Topo Chico", "LaCroix", "Bubly", "Polar",
    "Spindrift", "Zevia", "Bai", "Hint", "Propel", "Pedialyte",
    "Monster", "Red Bull", "Rockstar", "Bang", "Reign", "Celsius",
    "Ghost", "Raze", "Ripped Fuel", "NOS", "Full Throttle", "AMP",
    
    # Alcoholic Beverages - Beer
    "Budweiser", "Bud Light", "Miller Lite", "Coors Light", "Corona",
    "Heineken", "Guinness", "Stella Artois", "Modelo", "Pacifico",
    "Dos Equis", "Tecate", "Sol", "Negra Modelo", "Victoria",
    "Samuel Adams", "Sierra Nevada", "New Belgium", "Lagunitas",
    "Stone Brewing", "Dogfish Head", "Bell's", "Founders", "Goose Island",
    "Ballast Point", "Firestone Walker", "Deschutes", "Russian River",
    "The Alchemist", "Tree House", "Other Half", "Monkish", "Trillium",
    
    # Alcoholic Beverages - Wine
    "Yellow Tail", "Barefoot", "Sutter Home", "Carlo Rossi", "Franzia",
    "Robert Mondavi", "Kendall-Jackson", "Meiomi", "Caymus", "Silver Oak",
    "Opus One", "Screaming Eagle", "Dom Pérignon", "Moët & Chandon",
    "Veuve Clicquot", "Krug", "Bollinger", "Cristal", "Perrier-Jouët",
    "Piper-Heidsieck", "Mumm", "Taittinger", "Roederer", "Laurent-Perrier",
    
    # Alcoholic Beverages - Spirits
    "Jack Daniel's", "Jim Beam", "Johnnie Walker", "Jameson", "Bushmills",
    "Bacardi", "Captain Morgan", "Smirnoff", "Absolut", "Grey Goose",
    "Belvedere", "Cîroc", "Ketel One", "Stoli", "Tito's", "Deep Eddy",
    "Hennessy", "Rémy Martin", "Courvoisier", "Martell", "D'Ussé",
    "Patrón", "Don Julio", "Jose Cuervo", "Casamigos", "Clase Azul",
    "1800", "Herradura", "El Tesoro", "Fortaleza", "Tanqueray",
    "Beefeater", "Hendrick's", "Bombay Sapphire", "The Botanist",
    "Aviation", "Empress 1908", "Monkey 47", "Roku", "Nikka",
    
    # Tobacco & Vaping
    "Marlboro", "Camel", "Newport", "Winston", "Pall Mall", "Parliament",
    "Virginia Slims", "Kool", "Salem", "Doral", "Basic", "Maverick",
    "Grizzly", "Copenhagen", "Skoal", "Red Man", "Juul", "Vuse",
    "Blu", "Logic", "Njoy", "SMOK", "Vaporesso", "GeekVape", "Voopoo",
    "Uwell", "Lost Vape", "Aspire", "Innokin", "Eleaf", "Joyetech",
    
    # Pet Food Brands
    "Purina", "Hill's", "Royal Canin", "Blue Buffalo", "Iams",
    "Eukanuba", "Pedigree", "Whiskas", "Friskies", "Fancy Feast",
    "Sheba", "Temptations", "Greenies", "Milk-Bone", "Beggin' Strips",
    "Pup-Peroni", "Purina ONE", "Beneful", "Pro Plan", "Beyond",
    "Taste of the Wild", "Orijen", "Acana", "Wellness", "Merrick",
    "Nutro", "Diamond", "Victor", "Fromm", "Zignature", "Farmina",
    
    # Pet Supplies
    "PetSmart", "Petco", "Chewy", "Pet Supplies Plus", "BarkBox",
    "Kong", "Nylabone", "Chuckit!", "Outward Hound", "West Paw",
    "ZippyPaws", "PetSafe", "Invisible Fence", "SportDOG", "Garmin",
    "Whistle", "Fi", "Tractive", "FitBark", "Petcube", "Furbo",
    "PetKit", "Litter Robot", "PetSafe ScoopFree", "PetSafe Drinkwell",
    "PetSafe Healthy Pet", "PetSafe Easy Walk", "PetSafe Gentle Leader",
    
    # Baby Brands
    "Pampers", "Huggies", "Luvs", "Seventh Generation", "Honest Company",
    "Babyganics", "Burt's Bees Baby", "Johnson's", "Aveeno Baby",
    "Mustela", "Weleda", "Earth Mama", "Ergobaby", "BabyBjörn",
    "Graco", "Chicco", "Britax", "UPPAbaby", "Bugaboo", "Nuna",
    "Stokke", "4moms", "Munchkin", "Boon", "Fisher-Price", "Skip Hop",
    "Summer Infant", "Safety 1st", "Evenflo", "Medela", "Philips Avent",
    "Dr. Brown's", "Tommee Tippee", "NUK", "MAM", "Comotomo",
    
    # Toy Brands
    "LEGO", "Mega Bloks", "Playmobil", "Fisher-Price", "Mattel",
    "Hasbro", "Barbie", "Hot Wheels", "Matchbox", "Tonka", "Little Tikes",
    "Step2", "Radio Flyer", "Melissa & Doug", "VTech", "LeapFrog",
    "Spin Master", "Nerf", "Play-Doh", "Monopoly", "Rubik's", "Slinky",
    "Etch A Sketch", "Easy-Bake", "Mr. Potato Head", "G.I. Joe",
    "Transformers", "My Little Pony", "Strawberry Shortcake",
    "Care Bears", "Rainbow Brite", "Cabbage Patch Kids", "Beanie Babies",
    "Silly Putty", "Play-Doh", "Lite-Brite", "Spyro", "Skylanders",
    
    # Video Game Brands
    "Nintendo", "Sony", "Microsoft", "Sega", "Capcom", "Square Enix",
    "Bandai Namco", "Konami", "Ubisoft", "Electronic Arts", "Activision",
    "Blizzard", "Bethesda", "Rockstar", "Take-Two", "2K", "Epic Games",
    "Valve", "CD Projekt", "FromSoftware", "PlatinumGames", "Insomniac",
    "Naughty Dog", "Santa Monica", "Guerrilla", "Sucker Punch", "Bungie",
    "Respawn", "DICE", "BioWare", "Obsidian", "inXile", "Double Fine",
    "Telltale", "Quantic Dream", "Supermassive", "Dontnod", "Life is Strange",
    
    # Board Games
    "Monopoly", "Risk", "Scrabble", "Clue", "Sorry!", "Trouble",
    "Battleship", "Connect 4", "Jenga", "Operation", "Mouse Trap",
    "Candy Land", "Chutes and Ladders", "The Game of Life", "Twister",
    "Pictionary", "Taboo", "Codenames", "Catan", "Ticket to Ride",
    "Pandemic", "Azul", "Splendor", "7 Wonders", "Terraforming Mars",
    "Wingspan", "Gloomhaven", "Root", "Scythe", "Everdell",
    
    # Card Games
    "Uno", "Phase 10", "Skip-Bo", "Rook", "Exploding Kittens",
    "Cards Against Humanity", "What Do You Meme?", "Apples to Apples",
    "Fluxx", "Munchkin", "Smash Up", "Epic Spell Wars", "Boss Monster",
    "Star Realms", "Hero Realms", "Magic: The Gathering", "Pokémon TCG",
    "Yu-Gi-Oh!", "Duel Masters", "Force of Will", "Weiss Schwarz",
    "KeyForge", "Flesh and Blood", "Digimon TCG", "Dragon Ball Z TCG",
    
    # Comic Books
    "Marvel", "DC Comics", "Image Comics", "Dark Horse Comics",
    "IDW Publishing", "Boom! Studios", "Dynamite Entertainment",
    "Valiant Comics", "Archie Comics", "Harvey Comics", "Gold Key",
    "Charlton Comics", "EC Comics", "Vertigo", "WildStorm", "Milestone",
    "Malibu Comics", "CrossGen", "Top Cow", "Avatar Press",
    
    # Manga Publishers
    "Shueisha", "Kodansha", "Shogakukan", "Hakusensha", "Square Enix",
    "Kadokawa", "Futabasha", "Akita Shoten", "Leed Publishing", "Ohzora",
    "Viz Media", "Yen Press", "Seven Seas", "Kodansha USA", "Dark Horse Manga",
    "Vertical", "Denpa", "J-Novel Club", "Sol Press", "Cross Infinite World",
    
    # Anime Studios
    "Studio Ghibli", "Kyoto Animation", "Sunrise", "Toei Animation",
    "Madhouse", "Bones", "Production I.G", "Ufotable", "Shaft",
    "A-1 Pictures", "CloverWorks", "WIT Studio", "MAPPA", "Studio Pierrot",
    "Studio Deen", "J.C. Staff", "Gainax", "Trigger", "Khara",
    "Shaft", "Silver Link", "Connect", "Diomedéa", "Lerche",
    
    # Streaming Platforms
    "Netflix", "Hulu", "Disney+", "HBO Max", "Peacock", "Paramount+",
    "Apple TV+", "Prime Video", "YouTube", "Twitch", "Tubi", "Pluto TV",
    "Crackle", "Vudu", "Plex", "Kanopy", "Hoopla", "Crunchyroll",
    "Funimation", "HIDIVE", "VRV", "RetroCrush", "Tubi", "Popcornflix",
    "IMDb TV", "Freevee", "Roku Channel", "Xumo", "Redbox",
    
    # Music Streaming
    "Spotify", "Apple Music", "Amazon Music", "Tidal", "Deezer",
    "Pandora", "SoundCloud", "Bandcamp", "Qobuz", "Napster",
    "YouTube Music", "Google Play Music", "iHeartRadio", "TuneIn",
    "SiriusXM", "Pandora", "Slacker", "Last.fm", "Genius", "Musixmatch",
    
    # Podcast Platforms
    "Spotify", "Apple Podcasts", "Google Podcasts", "Stitcher",
    "Podbean", "Castbox", "Overcast", "Castro", "Pocket Casts",
    "Player FM", "Podchaser", "Listen Notes", "Podtail", "Podyssey",
    "Goodpods", "Fountain", "Breaker", "RadioPublic", "Anchor",
    
    # Social Media Apps
    "TikTok", "Instagram", "Facebook", "Twitter", "Snapchat",
    "Pinterest", "LinkedIn", "Reddit", "Tumblr", "Twitch", "Discord",
    "Telegram", "Signal", "WhatsApp", "Messenger", "WeChat", "LINE",
    "Viber", "KakaoTalk", "QQ", "Weibo", "VK", "Mastodon", "Truth Social",
    "Gettr", "Parler", "Gab", "MeWe", "CloutHub", "Rumble",
    
    # Dating Apps
    "Tinder", "Bumble", "Hinge", "OkCupid", "Match.com", "eHarmony",
    "Plenty of Fish", "Coffee Meets Bagel", "Grindr", "Scruff",
    "Her", "Badoo", "Badoo", "Happn", "Clover", "Zoosk", "EliteSingles",
    "Jdate", "Christian Mingle", "SilverSingles", "OurTime", "Lumen",
    "Feeld", "#Open", "Lex", "Taimi", "Chappy", "Bristlr",
    
    # Fitness Apps
    "Strava", "Nike Run Club", "Adidas Running", "Runkeeper",
    "MapMyRun", "Runtastic", "Endomondo", "MyFitnessPal", "Lose It!",
    "Noom", "Weight Watchers", "Fitbit", "Garmin Connect", "Apple Fitness+",
    "Peloton", "Mirror", "Tonal", "Tempo", "FightCamp", "Hydrow",
    "Aaptiv", "Asana Rebel", "Daily Burn", "Openfit", "Glo", "Alo Moves",
    "Obé Fitness", "P.volve", "The Sculpt Society", "Megaformer",
    
    # Meditation Apps
    "Headspace", "Calm", "Insight Timer", "Ten Percent Happier",
    "Simple Habit", "Buddhify", "Smiling Mind", "Stop, Breathe & Think",
    "Breethe", "MyLife Meditation", "Mindfulness", "Aura", "Meditopia",
    "Sattva", "Chopra", "The Mindfulness App", "Omvana", "iBreathe",
    
    # Productivity Apps
    "Notion", "Evernote", "OneNote", "Google Keep", "Apple Notes",
    "Roam Research", "Obsidian", "RemNote", "Logseq", "Craft",
    "Bear", "Ulysses", "iA Writer", "Byword", "Scrivener", "Final Draft",
    "Trello", "Asana", "Monday.com", "ClickUp", "Airtable", "Basecamp",
    "Jira", "Confluence", "Slack", "Microsoft Teams", "Zoom", "Google Meet",
    "Cisco Webex", "GoToMeeting", "Join.me", "Whereby", "BlueJeans",
    
    # Password Managers
    "LastPass", "1Password", "Dashlane", "Bitwarden", "Keeper",
    "NordPass", "RoboForm", "Sticky Password", "Remembear", "LogMeOnce",
    "Zoho Vault", "TeamPassword", "Passbolt", "Psono", "Enpass",
    
    # VPN Services
    "NordVPN", "ExpressVPN", "Surfshark", "CyberGhost", "Private Internet Access",
    "ProtonVPN", "TunnelBear", "Hotspot Shield", "IPVanish", "VyprVPN",
    "Windscribe", "Mullvad", "PureVPN", "StrongVPN", "SaferVPN",
    "HideMyAss", "ZenMate", "Avira Phantom", "AVG Secure", "Bitdefender VPN",
    
    # Antivirus Software
    "Norton", "McAfee", "Bitdefender", "Kaspersky", "Avast", "AVG",
    "Malwarebytes", "ESET", "Trend Micro", "Sophos", "Panda", "F-Secure",
    "Webroot", "Comodo", "Avira", "BullGuard", "G Data", "VIPRE",
    "ZoneAlarm", "Ad Aware", "Spybot", "SUPERAntiSpyware",
    
    # Cloud Storage
    "Google Drive", "Dropbox", "OneDrive", "iCloud", "Box",
    "Mega", "pCloud", "Sync.com", "Tresorit", "SpiderOak",
    "IDrive", "Backblaze", "Carbonite", "CrashPlan", "Acronis",
    "Jottacloud", "Koofr", "IceDrive", "Filen", "Internxt",
    
    # Web Browsers
    "Google Chrome", "Safari", "Mozilla Firefox", "Microsoft Edge",
    "Opera", "Brave", "Vivaldi", "Tor Browser", "DuckDuckGo",
    "Epic Browser", "SRWare Iron", "Maxthon", "SlimBrowser",
    "Avant Browser", "Pale Moon", "SeaMonkey", "Waterfox",
    
    # Operating Systems
    "Windows 11", "Windows 10", "macOS", "Linux", "Ubuntu",
    "Fedora", "Debian", "CentOS", "Red Hat", "SUSE", "Arch Linux",
    "Manjaro", "Pop!_OS", "Elementary OS", "Zorin OS", "MX Linux",
    "Linux Mint", "Kali Linux", "Parrot OS", "Qubes OS", "Tails",
    
    # Smart Home
    "Amazon Alexa", "Google Nest", "Apple HomeKit", "Samsung SmartThings",
    "Philips Hue", "LIFX", "Nanoleaf", "TP-Link Kasa", "Belkin WeMo",
    "Leviton", "Lutron", "Hunter", "Honeywell", "Ecobee", "Nest Thermostat",
    "Ring", "Arlo", "Blink", "Wyze", "Eufy", "August", "Yale", "Schlage",
    "Kwikset", "Chamberlain", "MyQ", "Genie", "LiftMaster",
    
    # Streaming Devices
    "Roku", "Amazon Fire TV", "Apple TV", "Google Chromecast",
    "Nvidia Shield", "TiVo", "HDHomeRun", "Tablo", "AirTV",
    "Slingbox", "Xfinity Flex", "DirecTV Stream", "Hulu Live TV",
    "YouTube TV", "FuboTV", "Philo", "Sling TV", "Vidgo",
    
    # Fitness Wearables
    "Fitbit", "Garmin", "Apple Watch", "Samsung Galaxy Watch",
    "Google Pixel Watch", "Fossil", "Skagen", "Michael Kors",
    "Withings", "Nokia Health", "Polar", "Suunto", "Coros",
    "Whoop", "Oura Ring", "Circular Ring", "Ultrahuman",
    
    # Drones
    "DJI", "Autel Robotics", "Skydio", "Parrot", "Yuneec",
    "Holy Stone", "Potensic", "Hubsan", "Syma", "Eachine",
    "Ryze Tech", "HoverAir", "PowerVision", "Walkera", "Blade",
    
    # Cameras
    "Canon", "Nikon", "Sony", "Fujifilm", "Panasonic", "Olympus",
    "Leica", "Hasselblad", "Phase One", "Pentax", "Ricoh",
    "GoPro", "DJI", "Insta360", "Akaso", "Campark", "Apeman",
    "Kodak", "Polaroid", "Fujifilm Instax", "Leica Sofort",
    "Polaroid Now", "Polaroid Originals", "Mint Camera",
    
    # Lenses
    "Canon EF", "Canon RF", "Nikon F", "Nikon Z", "Sony E",
    "Fujifilm X", "Fujifilm GFX", "Micro Four Thirds", "L-Mount",
    "Leica M", "Leica L", "Hasselblad XCD", "Phase One XF",
    "Sigma", "Tamron", "Tokina", "Samyang", "Rokinon", "Laowa",
    "Zeiss", "Schneider", "Rodenstock", "Voigtländer", "Cosina",
    
    # Smart Home Appliances
    "Roomba", "Braava", "Ecovacs", "Roborock", "Shark IQ",
    "Eufy RoboVac", "Neato", "iRobot", "Miele", "Bosch",
    "Samsung", "LG", "Whirlpool", "GE", "Frigidaire", "Maytag",
    "KitchenAid", "Café", "Monogram", "Thermador", "Viking",
    "Wolf", "Sub-Zero", "Miele", "Gaggenau", "Smeg",
    
    # Coffee Makers
    "Keurig", "Nespresso", "Mr. Coffee", "Hamilton Beach",
    "Cuisinart", "Breville", "De'Longhi", "Saeco", "Jura",
    "Gaggia", "Rancilio", "La Marzocco", "Nuova Simonelli",
    "Victoria Arduino", "Faema", "Moccamaster", "Bonavita",
    "OXO", "Chemex", "Hario", "Aeropress", "French Press",
    
    # Kitchen Appliances
    "Instant Pot", "Ninja", "Vitamix", "Blendtec", "KitchenAid",
    "Cuisinart", "Breville", "Hamilton Beach", "Oster", "Black+Decker",
    "Braun", "Bodum", "Crock-Pot", "Rival", "West Bend",
    "Presto", "FryDaddy", "George Foreman", "Hamilton Beach",
    "Proctor Silex", "Toastmaster", "Sunbeam", "Farberware",
    
    # Power Tools
    "DeWalt", "Makita", "Milwaukee", "Bosch", "Ryobi", "Ridgid",
    "Craftsman", "Stanley", "Black+Decker", "Skil", "Porter-Cable",
    "Delta", "Jet", "Powermatic", "Grizzly", "Shop-Vac", "Husky",
    "Kobalt", "Hart", "Metabo", "Hilti", "Festool", "Festool",
    "Mafell", "Lamello", "Kreg", "JessEm", "Incra",
    
    # Hand Tools
    "Stanley", "Craftsman", "Klein Tools", "Channellock", "Vise-Grip",
    "Irwin", "Proto", "SK Hand Tool", "Wera", "Wiha", "Knipex",
    "Bahco", "Facom", "Snap-on", "Mac Tools", "Matco", "Cornwell",
    "GearWrench", "TEKTON", "Pittsburgh", "Pittsburgh Pro",
    
    # Gardening Tools
    "Fiskars", "Corona", "Felco", "Ames", "True Temper", "Union Tools",
    "Razor-Back", "Jackson", "Bully Tools", "Radius Garden",
    "Spear & Jackson", "Wolf-Garten", "Gardena", "Hozelock",
    "Claber", "Rain Bird", "Orbit", "Melnor", "Gilmore",
    
    # Lawn Mowers
    "Toro", "Honda", "John Deere", "Cub Cadet", "Husqvarna",
    "Stihl", "Echo", "Shindaiwa", "RedMax", "Kawasaki",
    "Snapper", "Ariens", "Gravely", "Simplicity", "Ferris",
    "Bad Boy", "Hustler", "BigDog", "Scag", "Wright",
    "Greenworks", "EGO", "Ryobi", "Kobalt", "Worx",
    
    # Pressure Washers
    "Sun Joe", "Greenworks", "Ryobi", "Karcher", "Simpson",
    "Powerstroke", "Generac", "Briggs & Stratton", "Honda",
    "Yamaha", "Subaru", "Mi-T-M", "Landa", "Hydro Tek",
    
    # Generators
    "Generac", "Honda", "Yamaha", "Briggs & Stratton",
    "Champion", "Westinghouse", "DuroMax", "Duromax",
    "Firman", "Pulsar", "WEN", "All Power", "Powermate",
    "Craftsman", "Black+Decker", "DeWalt", "Ryobi",
    
    # Air Conditioners
    "LG", "Samsung", "Frigidaire", "GE", "Whirlpool",
    "Haier", "Midea", "TCL", "Hisense", "Panasonic",
    "Mitsubishi", "Fujitsu", "Daikin", "Carrier", "Trane",
    "Lennox", "Rheem", "Ruud", "Goodman", "Amana",
    
    # Heaters
    "Dyson", "Vornado", "Lasko", "Honeywell", "DeLonghi",
    "Pelonis", "Presto", "Patton", "Comfort Zone",
    "Dr. Infrared", "Heat Storm", "EdenPURE", "Infrared",
    
    # Vacuum Cleaners
    "Dyson", "Shark", "Bissell", "Hoover", "Miele",
    "Sebo", "Lindhaus", "Windsor", "ProTeam", "Sanitaire",
    "Kirby", "Rainbow", "Filter Queen", "Electrolux",
    "Eureka", "Oreck", "Riccar", "Simplicity", "Cleva",
    
    # Floor Care
    "Bissell", "Hoover", "Rug Doctor", "Shark", "Dyson",
    "Bona", "Swiffer", "Pledge", "Murphy's Oil Soap",
    "Zep", "OxiClean", "Folex", "Spot Shot", "Resolve",
    
    # Air Purifiers
    "Honeywell", "Levoit", "Winix", "Coway", "Blueair",
    "Alen", "Austin Air", "IQAir", "Rabbit Air", "GermGuardian",
    "Hamilton Beach", "Holmes", "Oreck", "Friedrich",
    
    # Water Filters
    "Brita", "PUR", "ZeroWater", "Aquasana", "Culligan",
    "Pentair", "GE", "Whirlpool", "Kenmore", "Frigidaire",
    "Samsung", "LG", "Maytag", "Amana", "KitchenAid",
    
    # Camping Gear
    "Coleman", "The North Face", "Marmot", "Mountain Hardwear",
    "Black Diamond", "MSR", "Jetboil", "GSI Outdoors",
    "Sea to Summit", "Therm-a-Rest", "Nemo", "Big Agnes",
    "REI", "Kelty", "Sierra Designs", "Eureka", "Ozark Trail",
    "Wenzel", "Core Equipment", "ALPS Mountaineering",
    
    # Hiking Gear
    "Merrell", "KEEN", "Salomon", "Hoka One One", "Altra",
    "La Sportiva", "Scarpa", "Zamberlan", "Lowa", "Hanwag",
    "Danner", "Vasque", "Asolo", "Keen", "Teva", "Chaco",
    "Bedrock", "Xero Shoes", "Lems", "Vivobarefoot",
    
    # Backpacks
    "JanSport", "The North Face", "Patagonia", "Osprey",
    "Deuter", "Gregory", "Mystery Ranch", "Arc'teryx",
    "Black Diamond", "Marmot", "Mountain Hardwear", "REI",
    "Kelty", "Granite Gear", "Gossamer Gear", "ULA",
    "ZPacks", "Hyperlite Mountain Gear", "Six Moon Designs",
    
    # Sleeping Bags
    "Marmot", "Mountain Hardwear", "The North Face", "Sierra Designs",
    "Nemo", "Big Agnes", "REI", "Kelty", "Eureka", "Coleman",
    "Western Mountaineering", "Feathered Friends", "Montbell",
    "Sea to Summit", "Therm-a-Rest", "Exped", "Nemo",
    
    # Tents
    "MSR", "Big Agnes", "Nemo", "Marmot", "Mountain Hardwear",
    "The North Face", "Sierra Designs", "REI", "Kelty", "Eureka",
    "Coleman", "Ozark Trail", "Wenzel", "Core Equipment",
    "ALPS Mountaineering", "Cabela's", "Bass Pro Shops",
    
    # Cooking Equipment
    "Yeti", "RTIC", "Pelican", "Grizzly", "Engel",
    "Igloo", "Coleman", "Stanley", "Thermos", "Hydro Flask",
    "Klean Kanteen", "S'well", "Takeya", "CamelBak",
    "Nalgene", "Gatorade", "Powerade", "BodyArmor",
    
    # Coolers
    "Yeti", "RTIC", "Pelican", "Grizzly", "Engel",
    "Orca", "Canyon", "K2", "MIL", "Bison",
    "Coleman", "Igloo", "Rubbermaid", "Stanley",
    
    # Water Bottles
    "Hydro Flask", "Yeti", "RTIC", "Klean Kanteen",
    "S'well", "Takeya", "CamelBak", "Nalgene", "Contigo",
    "Thermos", "Stanley", "Bubba", "Tervis", "Simple Modern",
    "Ello", "Corkcicle", "LARQ", "Lifefactory",
    
    # Bike Brands
    "Trek", "Giant", "Specialized", "Cannondale", "Scott",
    "Bianchi", "Cervelo", "Pinarello", "Colnago", "BMC",
    "Merida", "Cube", "Raleigh", "Schwinn", "Huffy",
    "Mongoose", "Diamondback", "Fuji", "Kona", "Santa Cruz",
    "Yeti", "Pivot", "Intense", "Norco", "Rocky Mountain",
    "Devinci", "Transition", "Evil", "Ibis", "Lynskey",
    "Moots", "Seven", "Independent Fabrication", "Firefly",
    
    # Bike Components
    "Shimano", "SRAM", "Campagnolo", "Rotor", "FSA",
    "RaceFace", "Easton", "ENVE", "Zipp", "Mavic",
    "Fulcrum", "DT Swiss", "Industry Nine", "Chris King",
    "Hope", "Paul Components", "White Industries", "Phil Wood",
    "Cane Creek", "Fox Racing Shox", "RockShox", "Marzocchi",
    "Manitou", "Ohlins", "DVO", "Cane Creek", "X-Fusion",
    
    # Running Shoes
    "Nike", "Adidas", "Asics", "Brooks", "New Balance",
    "Saucony", "Mizuno", "Hoka One One", "ON Running",
    "Altra", "Topo Athletic", "Inov-8", "Salomon",
    "Merrell", "Vibram", "Newton", "Pearl Izumi",
    
    # Athletic Apparel
    "Nike", "Adidas", "Under Armour", "Lululemon", "Athleta",
    "Fabletics", "Gymshark", "Alo Yoga", "Beyond Yoga",
    "Outdoor Voices", "Vuori", "Rhone", "Ten Thousand",
    "Public Rec", "Origin USA", "Born Primitive", "Hylete",
    "Virus", "2XU", "Orca", "Roka", "TYR", "Speedo",
    "Arena", "FINIS", "Aqua Sphere", "Zoggs",
    
    # Yoga Brands
    "Lululemon", "Alo Yoga", "Beyond Yoga", "Manduka",
    "Jade Yoga", "Gaiam", "Yogitoes", "Hugger Mugger",
    "B Mat", "Liforme", "Yogabody", "PrAna", "Hard Tail",
    "Onzie", "Teeki", "KiraGrace", "Zobha", "Electric Yoga",
    
    # Skincare Brands
    "CeraVe", "La Roche-Posay", "Neutrogena", "Olay", "Cetaphil",
    "Aveeno", "Eucerin", "Aquaphor", "Kiehl's", "SkinCeuticals",
    "Drunk Elephant", "The Ordinary", "Paula's Choice", "Sunday Riley",
    "Tatcha", "Summer Fridays", "Glow Recipe", "Kinship", "Biossance",
    "Herbivore", "Youth to the People", "Farmacy", "Krave Beauty",
    "Purito", "Cosrx", "Klairs", "Innisfree", "Etude House",
    "Laneige", "Sulwhasoo", "SK-II", "Shiseido", "Clé de Peau",
    "La Mer", "La Prairie", "Sisley", "Valmont", "111Skin",
    
    # Makeup Brands
    "Fenty Beauty", "Rare Beauty", "Kylie Cosmetics", "KKW Beauty",
    "Pat McGrath Labs", "Charlotte Tilbury", "MAC", "Bobbi Brown",
    "NARS", "Laura Mercier", "Make Up For Ever", "Anastasia Beverly Hills",
    "Huda Beauty", "Too Faced", "Urban Decay", "Tarte", "Benefit",
    "Smashbox", "Stila", "Cover FX", "Milk Makeup", "Glossier",
    "Ilia", "Tower 28", "Merit", "Saie", "Rose Inc.", "Jones Road",
    "Westman Atelier", "Kosas", "RMS Beauty", "W3LL People",
    "Vapour", "Kjaer Weis", "Rituel de Fille", "Aether Beauty",
    
    # Haircare Brands
    "Olaplex", "Kérastase", "Moroccanoil", "Bumble and Bumble",
    "Aveda", "Redken", "Matrix", "L'Oréal Professionnel", "Wella",
    "Schwarzkopf", "Paul Mitchell", "TIGI", "Bed Head", "Drybar",
    "Amika", "Living Proof", "Oribe", "Christophe Robin", "R+Co",
    "Virtue", "Crown Affair", "Ceremonia", "Briogeo", "Vegamour",
    "Nutrafol", "Hers", "Keeps", "Roman", "Hims",
    
    # Oral Care
    "Colgate", "Crest", "Sensodyne", "Arm & Hammer", "Tom's of Maine",
    "Hello", "Burt's Bees", "TheraBreath", "Listerine", "Scope",
    "ACT", "Philips Sonicare", "Oral-B", "Quip", "Bursten",
    "Goby", "Moon", "Boka", "Risewell", "Davids",
    
    # Shaving Brands
    "Gillette", "Schick", "Harry's", "Dollar Shave Club", "Billie",
    "Flamingo", "Venus", "Braun", "Philips Norelco", "Panasonic",
    "Remington", "Wahl", "Andis", "Oster", "BaByliss",
    
    # Men's Grooming
    "Jack Black", "Baxter of California", "Malin+Goetz",
    "Kiehl's", "Lab Series", "Clinique for Men", "Anthony",
    "Billy Jealousy", "American Crew", "Axe", "Old Spice",
    "Dove Men+Care", "Nivea Men", "L'Oréal Men Expert",
    "Brickell", "Beardbrand", "Honest Amish", "Badass Beard",
    
    # Feminine Care
    "Always", "Tampax", "Playtex", "Kotex", "Stayfree",
    "Carefree", "Summer's Eve", "Vagisil", "Monistat",
    "Seventh Generation", "The Honey Pot", "LOLA", "Cora",
    "Rael", "Saalt", "DivaCup", "Lunette", "Mooncup",
    "June", "Period Co.", "Aisle", "Modibodi", "Thinx",
    
    # Baby Care
    "Pampers", "Huggies", "Luvs", "Seventh Generation",
    "Honest Company", "Babyganics", "Burt's Bees Baby",
    "Johnson's", "Aveeno Baby", "Mustela", "Weleda",
    "Earth Mama", "Ergobaby", "BabyBjörn", "Graco",
    "Chicco", "Britax", "UPPAbaby", "Bugaboo", "Nuna",
    "Stokke", "4moms", "Munchkin", "Boon", "Skip Hop",
    "Summer Infant", "Safety 1st", "Evenflo",
    
    # Pet Care
    "Frontline", "Advantage", "NexGard", "Bravecto",
    "Heartgard", "Interceptor", "Sentinel", "Trifexis",
    "Capstar", "Comfortis", "Seresto", "Scalibor",
    "K9 Advantix", "Vectra", "Activyl", "Revolution",
    
    # Vitamins & Supplements
    "Nature Made", "Nature's Bounty", "Centrum", "One A Day",
    "GNC", "Vitamin Shoppe", "NOW Foods", "Solgar",
    "Garden of Life", "Megafood", "New Chapter", "Nordic Naturals",
    "Carlson Labs", "Jarrow Formulas", "Life Extension",
    "Thorne", "Pure Encapsulations", "Designs for Health",
    "Ortho Molecular", "Xymogen", "Metagenics",
    
    # Protein Powders
    "Optimum Nutrition", "BSN", "MuscleTech", "Dymatize",
    "Cellucor", "GNC", "BodyFortress", "EAS", "Met-Rx",
    "Labrada", "VPX", "BPI Sports", "RSP Nutrition",
    "Ghost", "Ryse", "Redcon1", "Myprotein", "Transparent Labs",
    "Kaged Muscle", "NutraBio", "Legion Athletics",
    
    # Energy Drinks
    "Red Bull", "Monster", "Rockstar", "Bang", "Reign",
    "Celsius", "Ghost", "Raze", "Ripped Fuel", "NOS",
    "Full Throttle", "AMP", "Venom", "VPX", "Venum",
    "Raze Energy", "Buck'd Up", "Gorilla Mind", "Ryse Fuel",
    
    # Sports Drinks
    "Gatorade", "Powerade", "BodyArmor", "Vitaminwater",
    "Propel", "Pedialyte", "BioSteel", "Skratch Labs",
    "Nuun", "Tailwind", "Gu Energy", "Clif Shot",
    "Honey Stinger", "Science in Sport", "Maurten",
    
    # Snack Bars
    "Clif Bar", "Luna Bar", "Kind Bar", "RXBAR", "Larabar",
    "Quest Bar", "Built Bar", "Pure Protein", "Think Thin",
    "Atkins", "Zone Perfect", "Balance Bar", "MET-Rx",
    "PowerBar", "Gatorade Bar", "Nature Valley", "Quaker",
    "Kashi", "Cascadian Farm", "Bear Naked",
    
    # Cereal Brands
    "Kellogg's", "General Mills", "Post", "Quaker", "Kashi",
    "Cascadian Farm", "Nature's Path", "Barbara's", "Erewhon",
    "Arrowhead Mills", "Bobs Red Mill", "Seven Sundays",
    "Purely Elizabeth", "Love Grown", "EnviroKidz",
    
    # Yogurt Brands
    "Chobani", "Greek Gods", "Fage", "Oikos", "YoPlus",
    "Yoplait", "Go-Gurt", "Activia", "Danonino", "Danimals",
    "Siggi's", "Noosa", "Tillamook", "Stonyfield",
    "Maple Hill", "Nancy's", "Brown Cow", "Wallaby",
    
    # Ice Cream Brands
    "Ben & Jerry's", "Haagen-Dazs", "Breyers", "Blue Bell",
    "Turkey Hill", "Edy's", "Dreyer's", "Tillamook",
    "Magnum", "Klondike", "Good Humor", "Popsicle",
    "Outshine", "Fruit Bars", "Creamies", "Jeni's",
    "Salt & Straw", "Van Leeuwen", "McConnell's",
    
    # Frozen Foods
    "Birds Eye", "Green Giant", "Stouffer's", "Lean Cuisine",
    "Healthy Choice", "Marie Callender's", "Banquet",
    "Swanson", "Hungry-Man", "Tombstone", "Red Baron",
    "DiGiorno", "California Pizza Kitchen", "Freschetta",
    "Amy's Kitchen", "Evol", "Saffron Road", "Luvo",
    
    # Canned Goods
    "Campbell's", "Progresso", "Healthy Choice", "Amy's",
    "Wolfgang Puck", "Pacific Foods", "Imagine Foods",
    "Trader Joe's", "365 Everyday Value", "Whole Foods 365",
    "Hunt's", "Del Monte", "Libby's", "Dole", "Green Giant",
    
    # Pasta Brands
    "Barilla", "De Cecco", "Ronzoni", "Mueller's", "San Giorgio",
    "Prince", "Creamette", "Skinner", "La Moderna",
    "Bionaturae", "Jovial", "Rummo", "Garofalo", "Delallo",
    "Montebello", "Divella", "Voiello", "Buitoni",
    
    # Sauce Brands
    "Prego", "Ragu", "Classico", "Bertolli", "Newman's Own",
    "Hunt's", "Del Monte", "Muir Glen", "Francesco Rinaldi",
    "Mezzetta", "Rao's", "Victoria", "Carbone", "Olivieri",
    
    # Condiment Brands
    "Heinz", "Hunt's", "Del Monte", "French's", "Gulden's",
    "Frank's RedHot", "Tabasco", "Cholula", "Tapatío",
    "Valentina", "Sriracha", "Sambal Oelek", "Gochujang",
    "Kewpie", "Best Foods", "Hellmann's", "Miracle Whip",
    "Kraft", "Duke's", "Blue Plate", "Sir Kensington's",
    "Primal Kitchen", "Tessemae's", "Stonewall Kitchen",
    
    # Spice Brands
    "McCormick", "Badia", "Goya", "Spice Islands",
    "Simply Organic", "Frontier Co-op", "Penzey's",
    "The Spice House", "Savory Spice", "Spicely",
    "Dragonfly", "Watkins", "Durkee", "French's",
    
    # Baking Brands
    "King Arthur", "Gold Medal", "Pillsbury", "Betty Crocker",
    "Duncan Hines", "Krusteaz", "Jiffy", "Bisquick",
    "Red Star", "Fleischmann's", "Saf-Instant", "Bob's Red Mill",
    "Hershey's", "Nestlé", "Ghirardelli", "Guittard",
    "Valrhona", "Callebaut", "Merckens", "Peter's",
    
    # Cooking Oil Brands
    "Crisco", "Wesson", "Mazola", "Bertolli", "Colavita",
    "Filippo Berio", "Pompeian", "Lucini", "California Olive Ranch",
    "Spectrum", "Nutiva", "Dr. Bronner's", "Carrington Farms",
    "La Tourangelle", "Oleo", "Goya", "Badia",
    
    # Rice Brands
    "Uncle Ben's", "Minute Rice", "Carolina", "Mahatma",
    "Success", "Riceland", "Lundberg", "Botan",
    "Nishiki", "Kokuho Rose", "Tamaki", "Shirakiku",
    "Three Ladies", "Golden Elephant", "Dragon",
    
    # Bean Brands
    "Goya", "Bush's", "Randall's", "Eden Foods",
    "Westbrae", "Amy's", "S&W", "Hanover",
    "La Preferida", "El Mexicano", "La Costeña",
    "Herdez", "Embasa", "El Pato",
    
    # International Foods
    "Goya", "La Costeña", "Herdez", "Embasa", "El Pato",
    "Badia", "Sazon Goya", "Conchita", "La Preferida",
    "El Mexicano", "El Guapo", "El Yucateco", "Cholula",
    "Tapatío", "Valentina", "Kikkoman", "La Choy",
    "House of Tsang", "Sun Noodle", "Shirakiku", "Nishiki",
    "Botan", "Kokuho Rose", "Three Ladies", "Golden Elephant",
    "Dragon", "Thai Kitchen", "Aroy-D", "Mae Ploy",
    "Maesri", "Chaokoh", "Squid", "Pantai",
    
    # Organic Brands
    "Annie's", "Amy's", "Earthbound Farm", "Organic Girl",
    "Taylor Farms", "Fresh Express", "Dole", "Del Monte",
    "Muir Glen", "Cascadian Farm", "Kashi", "Bear Naked",
    "Nature's Path", "Barbara's", "Erewhon", "Arrowhead Mills",
    "Bobs Red Mill", "365 Everyday Value", "Simple Truth",
    "Good & Gather", "O Organics", "Marketside",
    
    # Natural Foods
    "Larabar", "RXBAR", "Kind Bar", "Clif Bar", "Luna Bar",
    "Garden of Eatin'", "Terra", "Food Should Taste Good",
    "Late July", "Mary's Gone Crackers", "Crunchmaster",
    "Blue Diamond", "Wonderful", "Fisher", "Planters",
    "Emerald", "Diamond", "Sun-Maid", "Ocean Spray",
    "Craisins", "Mariani", "Sunbeam", "Dole",
    
    # Nut Butters
    "Jif", "Skippy", "Peter Pan", "Smucker's", "Justin's",
    "RX Nut Butter", "Barney Butter", "Maranatha",
    "Once Again", "Santa Cruz", "Artisana", "Wild Friends",
    "NuttZo", "Peanut Butter & Co.", "Fix & Fogg",
    
    # Jams & Jellies
    "Smucker's", "Welch's", "Polaner", "Bonne Maman",
    "Hero", "Tiptree", "Bove's", "Stonewall Kitchen",
    "Sarabeth's", "American Spoon", "Dalmatia",
    
    # Honey Brands
    "Sue Bee", "Busy Bee", "Dutch Gold", "Nature Nate's",
    "Wedderspoon", "Manuka Health", "Comvita",
    "Y.S. Eco Bee Farms", "Beekeeper's Naturals",
    "Local Hive", "Burleson's", "Rice's",
    
    # Syrup Brands
    "Mrs. Butterworth's", "Log Cabin", "Aunt Jemima",
    "Hungry Jack", "Vermont Maid", "Cary's", "Maple Grove",
    "Spring Tree", "Camp", "Coombs Family Farms",
    "Runamok", "Slopeside", "Crown Maple",
    
    # Dairy Brands
    "Horizon Organic", "Organic Valley", "Land O'Lakes",
    "Kerrygold", "Tillamook", "Cabot", "Cracker Barrel",
    "Kraft", "Sargento", "Boar's Head", "BelGioioso",
    "Frigo", "Polly-O", "Galbani", "Sorrento",
    
    # Cheese Brands
    "Kraft", "Sargento", "Tillamook", "Cabot", "Cracker Barrel",
    "Boar's Head", "BelGioioso", "Frigo", "Polly-O",
    "Galbani", "Sorrento", "Miyoko's", "Daiya", "Follow Your Heart",
    "Violife", "Chao", "Treeline", "Kite Hill",
    
    # Meat Brands
    "Tyson", "Perdue", "Sanderson Farms", "Pilgrim's",
    "Butterball", "Jennie-O", "Hormel", "Smithfield",
    "Oscar Mayer", "Hillshire Farm", "Johnsonville",
    "Bob Evans", "Jimmy Dean", "Applegate", "Wellshire",
    "Pederson's", "Hempler's", "Niman Ranch", "Snake River Farms",
    
    # Seafood Brands
    "Chicken of the Sea", "Bumble Bee", "StarKist",
    "Wild Planet", "Safe Catch", "Crown Prince",
    "Ortiz", "Matiz", "Patagonia Provisions",
    "Fishwife", "Cole's", "Dr. Praeger's",
    
    # Plant-Based Meat
    "Beyond Meat", "Impossible Foods", "Gardein",
    "MorningStar Farms", "Boca", "Quorn", "Field Roast",
    "Tofurky", "Lightlife", "Upton's Naturals",
    "Sweet Earth", "Alpha Foods", "Daring", "Rebellyous",
    "Meati", "Prime Roots", "MyForest Foods",
    
    # Tofu & Tempeh
    "Nasoya", "House Foods", "Hodo", "Wildwood",
    "Tofurky", "Lightlife", "Westsoy", "Sunrise Soya",
    "Twin Oaks", "Tempeh Boys", "Smiling Hara",
    
    # Coffee Brands
    "Starbucks", "Dunkin'", "Tim Hortons", "Peet's",
    "Caribou", "Intelligentsia", "Blue Bottle", "Stumptown",
    "Counter Culture", "Philz", "La Colombe", "Biggby",
    "Scooter's", "Dutch Bros", "Dunn Brothers",
    "Cafe Bustelo", "Cafe La Llave", "Medaglia D'Oro",
    "Illy", "Lavazza", "Nespresso", "Keurig",
    "Green Mountain", "Newman's Own", "Folgers",
    "Maxwell House", "Yuban", "Chock full o'Nuts",
    "Eight O'Clock", "Community Coffee", "Seattle's Best",
    "Death Wish", "Black Rifle", "Rise Brewing",
    
    # Tea Brands
    "Lipton", "Tetley", "Bigelow", "Twinings",
    "Harney & Sons", "Teavana", "Tazo", "Stash",
    "Yogi Tea", "Traditional Medicinals", "Celestial Seasonings",
    "Mighty Leaf", "Numi", "Rishi", "Smith Teamaker",
    "Bellocq", "Palais des Thes", "Mariage Freres",
    "Kusmi", "Dammann Freres", "Fauchon", "Bettys",
    "Fortnum & Mason", "Harrods", "Whittard",
    
    # Juice Brands
    "Tropicana", "Minute Maid", "Simply Orange", "Florida's Natural",
    "Ocean Spray", "Welch's", "Mott's", "V8", "Naked Juice",
    "Bolthouse Farms", "Odwalla", "Evolution Fresh",
    "Suja", "BluePrint", "Pressed Juicery", "Juice Press",
    "The Daily Harvest", "Rebbl", "Harmless Harvest",
    "CocoJoy", "Vita Coco", "Zico", "Harmless Coconut",
    
    # Soda Brands
    "Coca-Cola", "Diet Coke", "Coke Zero", "Pepsi",
    "Diet Pepsi", "Pepsi Zero", "Mountain Dew", "Dr Pepper",
    "Sprite", "Fanta", "7-Up", "A&W", "Barq's",
    "Canada Dry", "Schweppes", "Seagram's", "Vernors",
    "Moxie", "Cheerwine", "Ale-8-One", "Big Red",
    "RC Cola", "Diet Rite", "Nehi", "Faygo",
    
    # Water Brands
    "Aquafina", "Dasani", "Poland Spring", "Deer Park",
    "Ozarka", "Zephyrhills", "Ice Mountain", "Arrowhead",
    "Crystal Geyser", "Nestlé Pure Life", "Evian",
    "Fiji", "Voss", "Perrier", "San Pellegrino",
    "Topo Chico", "LaCroix", "Bubly", "Polar",
    "Spindrift", "Hint", "Propel", "Smartwater",
    "Essentia", "Core Water", "Flow", "Boxed Water",
    
    # Food Delivery Services
    "HelloFresh", "Blue Apron", "Home Chef", "Sun Basket",
    "Green Chef", "Purple Carrot", "Daily Harvest",
    "Splendid Spoon", "Freshly", "Factor 75",
    "Territory Foods", "CookUnity", "Thistle",
    "Mosaic Foods", "Hungryroot", "Veestro",
    
    # Meal Prep Brands
    "Lean Cuisine", "Healthy Choice", "Stouffer's",
    "Marie Callender's", "Banquet", "Hungry-Man",
    "Amy's Kitchen", "Evol", "Saffron Road", "Luvo",
    "Sweet Earth", "Dr. Praeger's", "Cedarlane",
    
    # Restaurant Chains
    "McDonald's", "Burger King", "Wendy's", "KFC",
    "Taco Bell", "Pizza Hut", "Domino's", "Papa John's",
    "Little Caesars", "Subway", "Chipotle", "Qdoba",
    "Moe's", "Panera Bread", "Starbucks", "Dunkin'",
    "Tim Hortons", "Coffee Bean", "Peet's", "Dutch Bros",
    "Olive Garden", "Red Lobster", "LongHorn Steakhouse",
    "Outback", "Texas Roadhouse", "Logan's", "Chili's",
    "Applebee's", "TGI Fridays", "Ruby Tuesday",
    "Cracker Barrel", "Denny's", "IHOP", "Waffle House",
    "Bob Evans", "Golden Corral", "Buffet", "Ponderosa",
    "Bonanza", "Sizzler", "Ryan's", "Hometown Buffet",
    
    # Fast Casual
    "Five Guys", "In-N-Out", "Whataburger", "Sonic",
    "A&W", "Dairy Queen", "Arby's", "Jack in the Box",
    "Carl's Jr.", "Hardee's", "White Castle", "Krystal",
    "Checkers", "Rally's", "Popeyes", "Church's",
    "Bojangles", "Raising Cane's", "Zaxby's",
    "Chick-fil-A", "Culver's", "Freddy's", "Steak 'n Shake",
    
    # Pizza Chains
    "Domino's", "Pizza Hut", "Papa John's", "Little Caesars",
    "Marco's", "Hungry Howie's", "Jet's", "Donatos",
    "Papa Murphy's", "MOD Pizza", "Blaze Pizza", "Pieology",
    "&pizza", "Mellow Mushroom", "Pizza Ranch",
    "Happy Joe's", "Casey's", "Godfather's", "Round Table",
    
    # Asian Restaurants
    "P.F. Chang's", "Pei Wei", "Panda Express",
    "Manchu Wok", "Leeann Chin", "Pick Up Stix",
    "Wok Box", "Noodles & Company", "Pho Hoa",
    "Pho 24", "Thai Express", "Thai Basil", "Sushi King",
    "Genji", "Wasabi", "Yo! Sushi", "Itsu", "Wagamama",
    "Yoshinoya", "Sukiya", "Matsuya", "Ootoya",
    "Pepper Lunch", "Hotto Motto", "Freshness Burger",
    "Mos Burger", "First Kitchen", "Lotteria",
    
    # Mexican Restaurants
    "Chipotle", "Qdoba", "Moe's", "Baja Fresh",
    "Rubio's", "Del Taco", "Taco Time", "Taco John's",
    "Taco Cabana", "Taco Bueno", "Freebirds",
    "California Tortilla", "Chronic Tacos", "Taco Del Mar",
    "Taco Bell", "On the Border", "Chevy's",
    "El Torito", "Acapulco", "El Cholo",
    
    # Sandwich Shops
    "Subway", "Jersey Mike's", "Firehouse Subs",
    "Jimmy John's", "Potbelly", "Which Wich",
    "Penn Station", "Erbert & Gerbert's", "Portillo's",
    "Capriotti's", "Primo Hoagies", "Wawa",
    "Sheetz", "Kwik Trip", "Casey's", "Cumberland Farms",
    
    # Bakery Chains
    "Panera Bread", "Au Bon Pain", "Pret a Manger",
    "Einstein Bros", "Bruegger's", "Big Apple Bagels",
    "Manhattan Bagel", "Chesapeake Bagel", "Dunkin'",
    "Tim Hortons", "Krispy Kreme", "Duck Donuts",
    "Voodoo Doughnut", "Top Pot", "Glazed and Confused",
    "Shipley Do-Nuts", "Daylight Donuts", "LaMar's",
    "Cinnabon", "Mrs. Fields", "Great American Cookies",
    "Insomnia Cookies", "Tiff's Treats", "Cookie's",
    
    # Ice Cream Shops
    "Baskin-Robbins", "Dairy Queen", "Cold Stone",
    "Marble Slab", "Ben & Jerry's", "Häagen-Dazs",
    "Carvel", "Friendly's", "MaggieMoo's", "Sweet Frog",
    "Menchie's", "Yogurtland", "Pinkberry", "Red Mango",
    "Orange Leaf", "16 Handles", "Tasti D-Lite",
    "TCBY", "Yogurt Zone", "Berry Chill",
    
    # Candy Brands
    "Hershey's", "Mars", "Nestlé", "Ferrero", "Cadbury",
    "Lindt", "Ghirardelli", "Godiva", "Toblerone",
    "Ferrero Rocher", "Raffaello", "Mon Cheri",
    "M&M's", "Snickers", "Twix", "Milky Way",
    "3 Musketeers", "Mars Bar", "Bounty", "Maltesers",
    "Reese's", "Kit Kat", "Crunch", "Krackel",
    "Butterfinger", "Baby Ruth", "PayDay", "Zero",
    "Almond Joy", "Mounds", "York Peppermint Pattie",
    "Junior Mints", "Charleston Chew", "Tootsie Roll",
    "Dots", "Gummi Bears", "Gummi Worms", "Sour Patch Kids",
    "Swedish Fish", "Fruit Gushers", "Fruit Roll-Ups",
    "Fruit by the Foot", "Gushers", "Welch's Fruit Snacks",
    "Annie's", "Starburst", "Skittles", "Life Savers",
    "Candy Corn", "Peeps", "Cadbury Creme Egg",
    
    # Gum Brands
    "Wrigley's", "Orbit", "Trident", "Dentyne",
    "Extra", "Eclipse", "Big Red", "Juicy Fruit",
    "Doublemint", "Spearmint", "Winterfresh",
    "Bubblicious", "Hubba Bubba", "Fruit Stripe",
    "Bazooka", "Topps", "Chiclets", "Clorets",
    
    # Mint Brands
    "Altoids", "Tic Tac", "Ice Breakers", "Listerine",
    "Breath Savers", "Certs", "Velamints", "Smints",
    "Mentos", "Polo", "Trebor", "Mighty Mint",
    
    # Vitamin Brands
    "Centrum", "One A Day", "Nature Made", "Nature's Bounty",
    "GNC", "Vitamin Shoppe", "NOW Foods", "Solgar",
    "Garden of Life", "Megafood", "New Chapter", "Nordic Naturals",
    "Carlson Labs", "Jarrow Formulas", "Life Extension",
    "Thorne", "Pure Encapsulations", "Designs for Health",
    "Ortho Molecular", "Xymogen", "Metagenics", "Douglas Labs",
    "Standard Process", "Gaia Herbs", "Herb Pharm",
    "WishGarden", "Zand", "Boiron", "Hyland's",
    
    # Essential Oils
    "doTERRA", "Young Living", "Plant Therapy", "Edens Garden",
    "Rocky Mountain Oils", "Revive", "NOW Foods",
    "Aura Cacia", "Mountain Rose Herbs", "Plant Guru",
    "Healing Solutions", "ArtNaturals", "Majestic Pure",
    
    # Baby Formula
    "Similac", "Enfamil", "Gerber Good Start", "Earth's Best",
    "Baby's Only", "Happy Baby", "Plum Organics",
    "Parent's Choice", "Up & Up", "Kirkland Signature",
    
    # Baby Food
    "Gerber", "Beech-Nut", "Earth's Best", "Happy Baby",
    "Plum Organics", "Ella's Kitchen", "Peter Rabbit",
    "Sprout", "Once Upon a Farm", "Little Spoon",
    
    # Pet Food
    "Purina", "Hill's", "Royal Canin", "Blue Buffalo",
    "Iams", "Eukanuba", "Pedigree", "Whiskas",
    "Friskies", "Fancy Feast", "Sheba", "Temptations",
    "Greenies", "Milk-Bone", "Beggin' Strips", "Pup-Peroni",
    "Purina ONE", "Beneful", "Pro Plan", "Beyond",
    "Taste of the Wild", "Orijen", "Acana", "Wellness",
    "Merrick", "Nutro", "Diamond", "Victor", "Fromm",
    "Zignature", "Farmina", "NutriSource", "Chicken Soup",
    
    # Pet Treats
    "Milk-Bone", "Beggin' Strips", "Pup-Peroni",
    "Greenies", "Dentastix", "Pedigree Dentastix",
    "Whiskas Temptations", "Friskies Party Mix",
    "Meow Mix", "Pounce", "Pounce Cat Treats",
    "Bonkers", "Bocce's", "Charlee Bear", "Old Mother Hubbard",
    
    # Pet Medications
    "Frontline", "Advantage", "NexGard", "Bravecto",
    "Heartgard", "Interceptor", "Sentinel", "Trifexis",
    "Capstar", "Comfortis", "Seresto", "Scalibor",
    "K9 Advantix", "Vectra", "Activyl", "Revolution",
    
    # Pet Accessories
    "Kong", "Nylabone", "Chuckit!", "Outward Hound",
    "West Paw", "ZippyPaws", "PetSafe", "Invisible Fence",
    "SportDOG", "Garmin", "Whistle", "Fi", "Tractive",
    "FitBark", "Petcube", "Furbo", "PetKit",
    "Litter Robot", "PetSafe ScoopFree", "PetSafe Drinkwell",
    
    # Pet Carriers
    "Sleepypod", "Pet Gear", "Sherpa", "Petmate",
    "Petsfit", "AmazonBasics", "Mr. Peanut's", "Snoozer",
    "Kurgo", "Ruffwear", "K9 Sport Sack", "PetAmi",
    
    # Pet Beds
    "K&H Pet Products", "FurHaven", "PetFusion",
    "Petmate", "PetCo", "Chewy", "AmazonBasics",
    "BarkBox", "Bully Beds", "Snoozer", "Majestic Pet",
    
    # Pet Toys
    "Kong", "Nylabone", "Chuckit!", "Outward Hound",
    "West Paw", "ZippyPaws", "JW Pet", "PetSafe",
    "Ethical Pet", "Multipet", "Petstages", "Pet Zone",
    "Bond & Co", "GoDog", "Fluff & Tuff",
    
    # Pet Bowls
    "Neater Feeder", "PetFusion", "PetSafe", "Kong",
    "JW Pet", "Van Ness", "Petmate", "OurPets",
    "Bergan", "Pioneer Pet", "CatH2O", "PetKit",
    
    # Pet Grooming
    "Furminator", "Safari", "Andis", "Wahl", "Oster",
    "ConairPRO", "PetEdge", "Artero", "Chris Christensen",
    "ShowTech", "Mikki", "Master Grooming Tools",
    
    # Pet Shampoo
    "Burt's Bees", "Earthbath", "TropiClean", "Bio-Groom",
    "Veterinary Formula", "SynergyLabs", "Espree",
    "Nature's Miracle", "Wahl", "Chris Christensen",
    "Isle of Dogs", "FURminator", "Buddy Wash",
    
    # Dental Care
    "Oral-B", "Crest", "Colgate", "Sensodyne", "Tom's",
    "Hello", "Burt's Bees", "TheraBreath", "Listerine",
    "Scope", "ACT", "Philips Sonicare", "Quip",
    "Bursten", "Goby", "Moon", "Boka", "Risewell",
    "Davids", "Dr. Collins", "Dr. Plotka", "Dr. Tung's",
    
    # Floss Brands
    "Oral-B Glide", "Crest", "Colgate", "Reach",
    "Plackers", "GUM", "DenTek", "Flossi",
    "Quip", "Burst", "Cocofloss", "Dr. Tung's",
    
    # Toothbrush Brands
    "Oral-B", "Crest", "Colgate", "Reach", "GUM",
    "Philips Sonicare", "Quip", "Bursten", "Goby",
    "Burst", "Moon", "Boka", "Risewell",
    
    # Mouthwash Brands
    "Listerine", "Scope", "ACT", "Crest", "Colgate",
    "TheraBreath", "Tom's", "Hello", "Burt's Bees",
    "SmartMouth", "CloSYS", "OraCare",
    
    # Whitening Brands
    "Crest Whitestrips", "Colgate Optic White",
    "Arm & Hammer", "Rembrandt", "GoSmile",
    "Auraglow", "Snow", "Moon", "Burst", "Quip",
    "Cocofloss", "Boka", "Risewell",
    
    # Razor Brands
    "Gillette", "Schick", "Harry's", "Dollar Shave Club",
    "Billie", "Flamingo", "Venus", "Braun", "Philips",
    "Panasonic", "Remington", "Wahl", "Andis", "Oster",
    
    # Shaving Cream
    "Gillette", "Schick", "Edge", "Skintimate",
    "Barbasol", "Aveeno", "Kiehl's", "Jack Black",
    "Baxter", "Malin+Goetz", "Harry's", "Billie",
    "Cremo", "Proraso", "Taylor of Old Bond Street",
    "Truefitt & Hill", "Geo F Trumper",
    
    # Aftershave
    "Nivea", "Aveeno", "Kiehl's", "Jack Black",
    "Baxter", "Malin+Goetz", "Harry's", "Cremo",
    "Proraso", "Taylor of Old Bond Street",
    "Truefitt & Hill", "Geo F Trumper", "Clubman",
    "Aqua Velva", "Old Spice", "Brut",
    
    # Men's Grooming Brands
    "Jack Black", "Baxter of California", "Malin+Goetz",
    "Kiehl's", "Lab Series", "Clinique for Men",
    "Anthony", "Billy Jealousy", "American Crew",
    "Axe", "Old Spice", "Dove Men+Care", "Nivea Men",
    "L'Oréal Men Expert", "Brickell", "Beardbrand",
    "Honest Amish", "Badass Beard", "Scotch Porter",
    "SheaMoisture Men", "Bevel", "Walker & Company",
    
    # Women's Grooming
    "Gillette Venus", "Schick Intuition", "Billie",
    "Flamingo", "Fur", "Bushbalm", "Tree Hut",
    "Skintimate", "Satin Care", "Eos", "Nivea",
    "Aveeno", "Dove", "Jergens", "Vaseline",
    
    # Hair Removal
    "Nair", "Veet", "Sally Hansen", "Parissa",
    "Gigi", "Cirepil", "Moom", "Sugar Me Smooth",
    "Shobha", "Completely Bare", "Nads",
    
    # Deodorant Brands
    "Secret", "Degree", "Dove", "Axe", "Old Spice",
    "Nivea", "Gillette", "Mitchum", "Certain Dri",
    "Tom's", "Native", "Lume", "Schmidt's",
    "Kopari", "Kosas", "Megababe", "Necessaire",
    "Salt & Stone", "Ursa Major", "Each & Every",
    
    # Soap Brands
    "Dove", "Ivory", "Dial", "Irish Spring",
    "Caress", "Lever 2000", "Zest", "Coast",
    "Safeguard", "Softsoap", "Method", "Mrs. Meyer's",
    "Dr. Bronner's", "Kirk's", "Grandpa's",
    "Yardley", "Pear's", "Clearly Natural",
    
    # Body Wash
    "Dove", "Olay", "Aveeno", "Nivea", "Caress",
    "Irish Spring", "Dial", "Softsoap", "Method",
    "Mrs. Meyer's", "Dr. Bronner's", "Tom's",
    "Native", "Schmidt's", "Kopari", "Megababe",
    
    # Lotion Brands
    "Jergens", "Nivea", "Aveeno", "Lubriderm",
    "Cetaphil", "CeraVe", "Eucerin", "AmLactin",
    "Gold Bond", "Vaseline", "Kiehl's", "La Mer",
    "L'Occitane", "Crabtree & Evelyn", "Bath & Body Works",
    "Victoria's Secret", "Philosophy", "Sol de Janeiro",
    
    # Sunscreen Brands
    "Coppertone", "Banana Boat", "Neutrogena",
    "Hawaiian Tropic", "BullFrog", "Supergoop!",
    "EltaMD", "La Roche-Posay", "CeraVe", "Aveeno",
    "Sun Bum", "Coola", "Supergoop!", "Shiseido",
    "Supergoop!", "Supergoop!", "Supergoop!",
    
    # Hand Sanitizer
    "Purell", "Germ-X", "Dial", "Softsoap",
    "Bath & Body Works", "Touchland", "Dr. Bronner's",
    "EO", "Mrs. Meyer's", "Method", "Everyone",
    "Germinator", "Zum", "CleanWell",
    
    # Toilet Paper
    "Charmin", "Cottonelle", "Angel Soft", "Scott",
    "Quilted Northern", "Seventh Generation",
    "Marcal", "Green Forest", "Who Gives A Crap",
    "Caboo", "Bamboo", "No. 2",
    
    # Paper Towels
    "Bounty", "Viva", "Sparkle", "Scott",
    "Brawny", "Seventh Generation", "Marcal",
    "Green Forest", "Who Gives A Crap", "Caboo",
    
    # Tissues
    "Kleenex", "Puffs", "Scotties", "Kirkland",
    "Up & Up", "CVS", "Walgreens", "Rite Aid",
    
    # Diapers
    "Pampers", "Huggies", "Luvs", "Seventh Generation",
    "Honest Company", "Babyganics", "Burt's Bees",
    "Dyper", "Hello Bello", "Cuties", "Parent's Choice",
    "Up & Up", "Kirkland Signature",
    
    # Baby Wipes
    "Huggies", "Pampers", "Luvs", "Seventh Generation",
    "Honest Company", "Babyganics", "Burt's Bees",
    "WaterWipes", "Dyper", "Hello Bello", "Cuties",
    "Parent's Choice", "Up & Up", "Kirkland",
    
    # Feminine Hygiene
    "Always", "Tampax", "Playtex", "Kotex", "Stayfree",
    "Carefree", "Summer's Eve", "Vagisil", "Monistat",
    "Seventh Generation", "The Honey Pot", "LOLA",
    "Cora", "Rael", "Saalt", "DivaCup", "Lunette",
    "Mooncup", "June", "Period Co.", "Aisle",
    "Modibodi", "Thinx", "Knix",
    
    # Cleaning Products
    "Clorox", "Lysol", "Mr. Clean", "Pine-Sol",
    "Fabuloso", "409", "Fantastik", "Windex",
    "Scrub Daddy", "Scrub Mommy", "Dawn", "Cascade",
    "Finish", "Tide", "Gain", "Downey", "Bounce",
    "Febreze", "Swiffer", "Pledge", "Murphy's Oil Soap",
    "Bar Keepers Friend", "Bon Ami", "Ajax", "Comet",
    
    # Laundry Detergent
    "Tide", "Gain", "Downey", "Bounce", "Febreze",
    "Persil", "Era", "Woolite", "Dreft", "Cheer",
    "All", "Arm & Hammer", "Purex", "Xtra",
    "Seventh Generation", "Mrs. Meyer's", "Method",
    "Dropps", "Blueland", "True Earth",
    
    # Fabric Softener
    "Downey", "Bounce", "Gain", "Snuggle",
    "Suavitel", "Seventh Generation", "Mrs. Meyer's",
    "Method", "Dropps", "Blueland", "True Earth",
    
    # Dish Soap
    "Dawn", "Cascade", "Palmolive", "Ajax", "Joy",
    "Seventh Generation", "Mrs. Meyer's", "Method",
    "Ecover", "Blueland", "Dropps", "Grove",
    
    # Dishwasher Detergent
    "Cascade", "Finish", "Seventh Generation",
    "Mrs. Meyer's", "Method", "Ecover", "Blueland",
    "Dropps", "Grove", "Puracy",
    
    # Trash Bags
    "Glad", "Hefty", "Reynolds", "Ziploc", "Kirkland",
    "Seventh Generation", "Simplehuman", "Method",
    "Hippo Sak", "Solo", "Heftex",
    
    # Storage Bags
    "Ziploc", "Glad", "Hefty", "Reynolds", "Kirkland",
    "Stasher", "ZipTop", "Blue Avocado",
    
    # Food Storage
    "Tupperware", "Rubbermaid", "LocknLock",
    "Pyrex", "Anchor Hocking", "Snapware", "OXO",
    "Sistema", "Ziploc", "Glad", "Hefty",
    
    # Water Bottles
    "Hydro Flask", "Yeti", "RTIC", "Klean Kanteen",
    "S'well", "Takeya", "CamelBak", "Nalgene",
    "Contigo", "Thermos", "Stanley", "Bubba",
    "Tervis", "Simple Modern", "Ello", "Corkcicle",
    "LARQ", "Lifefactory", "Pathwater",
    
    # Food Containers
    "Tupperware", "Rubbermaid", "LocknLock",
    "Pyrex", "Anchor Hocking", "Snapware", "OXO",
    "Sistema", "Ziploc", "Glad", "Hefty",
    "Glasslock", "Bentgo", "Omie", "LunchBots",
    
    # Lunch Boxes
    "L.L.Bean", "Lands' End", "Pottery Barn Kids",
    "Skip Hop", "Bentgo", "Omie", "LunchBots",
    "PlanetBox", "Yumbox", "Goodbyn", "EasyLunchboxes",
    "Fit & Fresh", "Built NY", "PackIt",
    
    # Kitchen Utensils
    "OXO", "KitchenAid", "Cuisinart", "Hamilton Beach",
    "Farberware", "Pampered Chef", "Le Creuset",
    "Staub", "Lodge", "Calphalon", "All-Clad",
    "Anolon", "Circulon", "T-fal", "Rachael Ray",
    
    # Cookware
    "Calphalon", "All-Clad", "Le Creuset", "Staub",
    "Lodge", "Cuisinart", "T-fal", "Rachael Ray",
    "Farberware", "Anolon", "Circulon", "Scanpan",
    "Swiss Diamond", "GreenPan", "GreenLife",
    
    # Bakeware
    "Wilton", "Pyrex", "Anchor Hocking", "CorningWare",
    "Le Creuset", "Staub", "Lodge", "Calphalon",
    "All-Clad", "Cuisinart", "T-fal", "Rachael Ray",
    "Nordic Ware", "USA Pan", "Chicago Metallic",
    
    # Knives
    "Wusthof", "Henckels", "Zwilling", "Shun",
    "Global", "Miyabi", "Mac", "Victorinox",
    "Cutco", "Lamsonsharp", "Dalstrong", "Mercer",
    "Cuisinart", "Calphalon", "KitchenAid",
    
    # Cutting Boards
    "OXO", "Epicurean", "John Boos", "CuttingBoard.com",
    "Larchwood", "Teakhaus", "Sonder LA", "Totally Bamboo",
    "Joseph Joseph", "Prodyne", "Cuisinart",
    
    # Glassware
    "Libbey", "Anchor Hocking", "Duralex", "Bormioli",
    "Luigi Bormioli", "Schott Zwiesel", "Riedel",
    "Spiegelau", "Waterford", "Mikasa", "Lenox",
    "Noritake", "Villeroy & Boch", "Rosenthal",
    
    # Dinnerware
    "Corelle", "Fiestaware", "Denby", "Portmeirion",
    "Spode", "Royal Doulton", "Wedgwood", "Noritake",
    "Mikasa", "Lenox", "Villeroy & Boch", "Rosenthal",
    "Heath Ceramics", "Jars Ceramics", "Emile Henry",
    
    # Flatware
    "Oneida", "Cambridge", "Towle", "Wallace",
    "Reed & Barton", "Gorham", "Kirk Stieff",
    "International Silver", "Yamazaki", "Lenox",
    "Mikasa", "Noritake", "Villeroy & Boch",
    
    # Kitchen Gadgets
    "OXO", "KitchenAid", "Cuisinart", "Hamilton Beach",
    "Pampered Chef", "Chef'n", "Zyliss", "Joseph Joseph",
    "Progressive", "RSVP International", "Fox Run",
    
    # Small Appliances
    "KitchenAid", "Cuisinart", "Breville", "Hamilton Beach",
    "Oster", "Black+Decker", "Proctor Silex",
    "Toastmaster", "Sunbeam", "Farberware", "De'Longhi",
    "Keurig", "Nespresso", "Mr. Coffee", "Crock-Pot",
    "Instant Pot", "Ninja", "Vitamix", "Blendtec",
    
    # Coffee Makers
    "Keurig", "Nespresso", "Mr. Coffee", "Hamilton Beach",
    "Cuisinart", "Breville", "De'Longhi", "Saeco",
    "Jura", "Gaggia", "Rancilio", "La Marzocco",
    "Nuova Simonelli", "Victoria Arduino", "Faema",
    "Moccamaster", "Bonavita", "OXO", "Chemex",
    "Hario", "Aeropress", "French Press",
    
    # Blenders
    "Vitamix", "Blendtec", "Ninja", "Nutribullet",
    "Magic Bullet", "Hamilton Beach", "Oster",
    "Cuisinart", "Breville", "KitchenAid",
    
    # Food Processors
    "Cuisinart", "KitchenAid", "Breville",
    "Hamilton Beach", "Black+Decker", "Oster",
    "Ninja", "Magimix", "Robot Coupe",
    
    # Stand Mixers
    "KitchenAid", "Bosch", "Ankarsrum", "Kenwood",
    "Cuisinart", "Breville", "Hamilton Beach",
    "Sunbeam", "Smeg", "Kitch", "Kitch",
    
    # Toasters
    "Cuisinart", "KitchenAid", "Breville", "Oster",
    "Hamilton Beach", "Black+Decker", "Proctor Silex",
    "Toastmaster", "Sunbeam", "Smeg", "Dualit",
    
    # Microwaves
    "Panasonic", "Sharp", "LG", "Samsung", "GE",
    "Whirlpool", "Maytag", "KitchenAid", "Frigidaire",
    "Bosch", "Miele", "Wolf", "Sub-Zero", "Viking",
    
    # Refrigerators
    "LG", "Samsung", "GE", "Whirlpool", "Maytag",
    "KitchenAid", "Frigidaire", "Bosch", "Miele",
    "Thermador", "Viking", "Sub-Zero", "Wolf",
    "Jenn-Air", "Café", "Monogram",
    
    # Freezers
    "GE", "Frigidaire", "Whirlpool", "Maytag",
    "Kenmore", "Magic Chef", "Danby", "Avanti",
    "Midea", "Hisense", "Haier",
    
    # Dishwashers
    "Bosch", "KitchenAid", "GE", "Whirlpool",
    "Maytag", "Frigidaire", "LG", "Samsung",
    "Miele", "Thermador", "Viking", "Wolf",
    "Jenn-Air", "Café", "Monogram",
    
    # Ranges
    "GE", "Whirlpool", "Maytag", "KitchenAid",
    "Frigidaire", "LG", "Samsung", "Bosch",
    "Miele", "Thermador", "Viking", "Wolf",
    "Jenn-Air", "Café", "Monogram", "BlueStar",
    
    # Ovens
    "GE", "Whirlpool", "Maytag", "KitchenAid",
    "Frigidaire", "LG", "Samsung", "Bosch",
    "Miele", "Thermador", "Viking", "Wolf",
    "Jenn-Air", "Café", "Monogram", "BlueStar",
    
    # Cooktops
    "GE", "Whirlpool", "Maytag", "KitchenAid",
    "Frigidaire", "LG", "Samsung", "Bosch",
    "Miele", "Thermador", "Viking", "Wolf",
    "Jenn-Air", "Café", "Monogram", "BlueStar",
    
    # Vent Hoods
    "GE", "Whirlpool", "Maytag", "KitchenAid",
    "Frigidaire", "LG", "Samsung", "Bosch",
    "Miele", "Thermador", "Viking", "Wolf",
    "Jenn-Air", "Café", "Monogram", "Zephyr",
    
    # Washers
    "LG", "Samsung", "GE", "Whirlpool", "Maytag",
    "Kenmore", "Frigidaire", "Bosch", "Miele",
    "Speed Queen", "Electrolux", "Amana",
    
    # Dryers
    "LG", "Samsung", "GE", "Whirlpool", "Maytag",
    "Kenmore", "Frigidaire", "Bosch", "Miele",
    "Speed Queen", "Electrolux", "Amana",
    
    # Air Conditioners
    "LG", "Samsung", "Frigidaire", "GE", "Whirlpool",
    "Haier", "Midea", "TCL", "Hisense", "Panasonic",
    "Mitsubishi", "Fujitsu", "Daikin", "Carrier",
    "Trane", "Lennox", "Rheem", "Ruud", "Goodman",
    "Amana", "Friedrich", "Honeywell",
    
    # Heaters
    "Dyson", "Vornado", "Lasko", "Honeywell",
    "DeLonghi", "Pelonis", "Presto", "Patton",
    "Comfort Zone", "Dr. Infrared", "Heat Storm",
    "EdenPURE", "Infrared", "Cadet", "Dimplex",
    
    # Humidifiers
    "Honeywell", "Vornado", "Dyson", "Crane",
    "Pure Enrichment", "Levoit", "TaoTronics",
    "Urpower", "Aircare", "Essick Air",
    
    # Dehumidifiers
    "Frigidaire", "hOmeLabs", "TCL", "Pro Breeze",
    "Ivation", "Vremi", "Seavon", "Pure Enrichment",
    "Aircare", "Essick Air", "AprilAire",
    
    # Fans
    "Dyson", "Vornado", "Lasko", "Honeywell",
    "Holmes", "Patton", "Comfort Zone", "Air King",
    "Big Ass Fans", "Hunter", "Casablanca",
    
    # Space Heaters
    "Dyson", "Vornado", "Lasko", "Honeywell",
    "DeLonghi", "Pelonis", "Presto", "Patton",
    "Comfort Zone", "Dr. Infrared", "Heat Storm",
    "EdenPURE", "Infrared", "Cadet", "Dimplex",
    
    # Irons
    "Rowenta", "Black+Decker", "Sunbeam",
    "Hamilton Beach", "Shark", "T-fal", "Chi",
    "Conair", "Panasonic", "Philips",
    
    # Steamers
    "Rowenta", "Shark", "Jiffy", "Steamfast",
    "PurSteam", "Conair", "Panasonic", "Philips",
    "Reliable", "Laurastar", "Prolux",
    
    # Sewing Machines
    "Singer", "Brother", "Janome", "Bernina",
    "Pfaff", "Baby Lock", "Juki", "Husqvarna Viking",
    "Elna", "White", "Kenmore",
    
    # Vacuum Cleaners
    "Dyson", "Shark", "Bissell", "Hoover", "Miele",
    "Sebo", "Lindhaus", "Windsor", "ProTeam",
    "Sanitaire", "Kirby", "Rainbow", "Filter Queen",
    "Electrolux", "Eureka", "Oreck", "Riccar",
    "Simplicity", "Cleva", "Miele", "Sebo",
    
    # Robot Vacuums
    "iRobot Roomba", "Shark IQ", "Eufy RoboVac",
    "Roborock", "Neato", "Ecovacs", "Xiaomi",
    "Coredy", "Ilife", "Pesco", "Mamnv",
    
    # Carpet Cleaners
    "Bissell", "Hoover", "Rug Doctor", "Shark",
    "Dyson", "Bona", "OxiClean", "Spot Shot",
    "Resolve", "Folex", "Zep",
    
    # Floor Polishers
    "Hoover", "Bissell", "Oreck", "Minuteman",
    "Nobles", "Advance", "Tennant", "Clarke",
    "Windsor", "Hako", "NSS",
    
    # Lighting
    "Philips", "GE", "Sylvania", "Cree",
    "Feit Electric", "Ecosmart", "Utilitech",
    "Sunlite", "TCP", "Satco", "Westinghouse",
    "Leviton", "Lutron", "Kichler", "Hinkley",
    "Progress Lighting", "Sea Gull Lighting",
    "Quoizel", "Murray Feiss", "Hudson Valley",
    "Visual Comfort", "Circa Lighting",
    
    # Light Bulbs
    "Philips Hue", "LIFX", "Nanoleaf", "GE Cync",
    "Sylvania Smart", "Cree Connected", "TCP Smart",
    "Feit Electric Smart", "Ecosmart Smart",
    "TP-Link Kasa", "Belkin WeMo", "Leviton",
    
    # Smart Lighting
    "Philips Hue", "LIFX", "Nanoleaf", "GE Cync",
    "Sylvania Smart", "Cree Connected", "TCP Smart",
    "Feit Electric Smart", "Ecosmart Smart",
    "TP-Link Kasa", "Belkin WeMo", "Leviton",
    "Lutron Caseta", "Innr", "Ikea Tradfri",
    
    # Ceiling Fans
    "Hunter", "Casablanca", "Minka-Aire",
    "Monte Carlo", "Emerson", "Harbor Breeze",
    "Hampton Bay", "Westinghouse", "Home Decorators",
    "Fanimation", "Quorum", "Modern Forms",
    
    # Furniture Brands
    "IKEA", "Ashley Furniture", "Rooms To Go",
    "Raymour & Flanigan", "Ethan Allen", "Herman Miller",
    "Steelcase", "Haworth", "Knoll", "West Elm",
    "Pottery Barn", "Crate & Barrel", "Williams Sonoma",
    "Restoration Hardware", "Arhaus", "La-Z-Boy",
    "Bassett", "Bernhardt", "Henredon", "Baker",
    "Century Furniture", "Hickory Chair", "Drexel",
    "Henkel Harris", "Karges", "Kindel",
    "Council", "Guy Chaddock", "Marge Carson",
    "Pearson", "Ralph Lauren Home", "Martha Stewart",
    
    # Mattress Brands
    "Tempur-Pedic", "Sleep Number", "Purple", "Casper",
    "Leesa", "Tuft & Needle", "Nectar", "Saatva",
    "Helix", "Brooklyn Bedding", "Bear", "Birch",
    "Avocado", "Amerisleep", "Loom & Leaf", "WinkBeds",
    "DreamCloud", "Layla", "Puffy", "Nolah",
    "Brentwood Home", "PlushBeds", "Serta", "Simmons",
    "Beautyrest", "Sealy", "Stearns & Foster",
    
    # Bedding
    "Brooklinen", "Parachute", "Boll & Branch",
    "Snowe", "Coyuchi", "Peacock Alley", "Frette",
    "Pratesi", "Sferra", "Matouk", "Yves Delorme",
    "St. Geneve", "Downlite", "Pacific Coast",
    "Hollander", "Cuddledown", "Feathered Friends",
    
    # Pillows
    "MyPillow", "Tempur-Pedic", "Purple", "Casper",
    "Coop Home Goods", "Brooklinen", "Parachute",
    "Boll & Branch", "Snowe", "Coyuchi", "Pacific Coast",
    "Hollander", "Cuddledown", "Feathered Friends",
    
    # Towels
    "Lands' End", "L.L.Bean", "Pottery Barn",
    "West Elm", "Crate & Barrel", "Brooklinen",
    "Parachute", "Boll & Branch", "Snowe", "Coyuchi",
    "Peacock Alley", "Frette", "Pratesi", "Sferra",
    "Matouk", "Yves Delorme", "Christy", "Cannon",
    "Fieldcrest", "Martex", "Utopia",
    
    # Bathroom Accessories
    "Simplehuman", "OXO", "Umbra", "InterDesign",
    "mDesign", "Bath & Body Works", "Yankee Candle",
    "WoodWick", "Bath & Body Works", "Method",
    "Mrs. Meyer's", "Dr. Bronner's", "Tom's",
    
    # Shower Heads
    "Moen", "Delta", "Kohler", "Grohe", "Hansgrohe",
    "American Standard", "Waterpik", "Speakman",
    "High Sierra", "Niagara", "Oxygenics",
    
]

# Initialize Firebase
try:
    if os.path.exists(config.FIREBASE_ADMIN_CREDENTIALS_PATH):
        cred = credentials.Certificate(config.FIREBASE_ADMIN_CREDENTIALS_PATH)
        firebase_app = firebase_admin.initialize_app(cred, {
            'storageBucket': config.FIREBASE_CLIENT_CONFIG['storageBucket']
        })
        firebase_db = firestore.client()
        firebase_bucket = storage.bucket()
        print("✓ Firebase initialized successfully")
    else:
        print("⚠ Firebase admin key not found, using local storage only")
        firebase_db = None
        firebase_bucket = None
except Exception as e:
    print(f"⚠ Error initializing Firebase: {e}")
    firebase_db = None
    firebase_bucket = None

# Initialize PayPal
paypalrestsdk.configure({
    "mode": config.PAYPAL_MODE,
    "client_id": config.PAYPAL_CLIENT_ID,
    "client_secret": config.PAYPAL_CLIENT_SECRET
})

# Initialize scheduler for automated tasks
scheduler = BackgroundScheduler()
scheduler.start()

# ===========================================
# Email Notification Functions
# ===========================================
def send_email_notification(to_email, subject, body_html):
    """Send email notification using SMTP"""
    try:
        msg = MIMEMultipart('alternative')
        msg['Subject'] = subject
        msg['From'] = app.config['MAIL_DEFAULT_SENDER']
        msg['To'] = to_email
        
        # Create HTML version
        html_part = MIMEText(body_html, 'html')
        msg.attach(html_part)
        
        # Send email
        with smtplib.SMTP(app.config['MAIL_SERVER'], app.config['MAIL_PORT']) as server:
            server.starttls()
            server.login(app.config['MAIL_USERNAME'], app.config['MAIL_PASSWORD'])
            server.send_message(msg)
        
        print(f"✓ Email sent to {to_email}")
        return True
    except Exception as e:
        print(f"✗ Email sending failed: {e}")
        return False

def create_notification_email_template(notification_type, data):
    """Create HTML email template for notifications"""
    templates = {
        'match': f"""
        <h2>🔍 Potential Match Found!</h2>
        <p>We found a potential match for your item: {data.get('item_title', 'Unknown')}</p>
        <p><strong>Match Score:</strong> {data.get('match_score', 0)}%</p>
        <p><a href="{data.get('link', '#')}">Click here to view the details.</a></p>
        """,
        'claim_received': f"""
        <h2>📝 New Claim Received</h2>
        <p>Someone has claimed your item: {data.get('item_title', 'Unknown')}</p>
        <p>Please review the claim in your dashboard.</p>
        """,
        'claim_approved': f"""
        <h2>✅ Claim Approved</h2>
        <p>Your claim for {data.get('item_title', 'Unknown')} has been approved!</p>
        <p>The item has been marked as resolved.</p>
        """,
        'claim_rejected': f"""
        <h2>❌ Claim Rejected</h2>
        <p>Your claim for {data.get('item_title', 'Unknown')} has been rejected.</p>
        <p>Contact support if you believe this is a mistake.</p>
        """,
        'report_submitted': f"""
        <h2>📋 Report Submitted</h2>
        <p>Your {data.get('item_type', 'item')} report for {data.get('item_title', 'Unknown')} has been submitted successfully.</p>
        <p>We'll notify you when matches are found.</p>
        """
    }
    
    base_template = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <style>
            body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
            .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
            .header {{ background: #2e7d32; color: white; padding: 20px; text-align: center; }}
            .content {{ padding: 20px; background: #f9f9f9; }}
            .footer {{ text-align: center; padding: 20px; font-size: 12px; color: #666; }}
            .button {{ background: #2e7d32; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>Campus Recovery Network</h1>
            </div>
            <div class="content">
                {templates.get(notification_type, '<p>Notification</p>')}
            </div>
            <div class="footer">
                <p>© 2024 Campus Recovery Network. All rights reserved.</p>
                <p>This is an automated message, please do not reply.</p>
            </div>
        </div>
    </body>
    </html>
    """
    return base_template

# ===========================================
# Enhanced AI Assistant with Memory and Context
# ===========================================
class ConversationMemory:
    """Stores and retrieves conversation context for each user"""
    def __init__(self):
        self.memory_file = 'conversation_memory.pkl'
        self.memories = self.load_memories()
        self.context_size = 15
    
    def load_memories(self):
        try:
            if os.path.exists(self.memory_file):
                with open(self.memory_file, 'rb') as f:
                    return pickle.load(f)
        except:
            pass
        return {}
    
    def save_memories(self):
        try:
            with open(self.memory_file, 'wb') as f:
                pickle.dump(self.memories, f)
        except:
            pass
    
    def get_user_memory(self, user_id):
        if user_id not in self.memories:
            self.memories[user_id] = {
                'conversation': [],
                'last_interaction': None,
                'user_info': {},
                'preferences': {},
                'report_in_progress': None,
                'report_data': {}
            }
        return self.memories[user_id]
    
    def add_message(self, user_id, role, content):
        memory = self.get_user_memory(user_id)
        message = {
            'role': role,
            'content': content,
            'timestamp': datetime.now()
        }
        memory['conversation'].append(message)
        
        if len(memory['conversation']) > self.context_size:
            memory['conversation'] = memory['conversation'][-self.context_size:]
        
        memory['last_interaction'] = datetime.now()
        self.save_memories()
    
    def get_context(self, user_id, max_messages=5):
        memory = self.get_user_memory(user_id)
        return memory['conversation'][-max_messages:] if memory['conversation'] else []
    
    def update_user_info(self, user_id, info):
        memory = self.get_user_memory(user_id)
        memory['user_info'].update(info)
        self.save_memories()
    
    def start_report(self, user_id, item_type):
        memory = self.get_user_memory(user_id)
        memory['report_in_progress'] = {
            'item_type': item_type,
            'step': 'title',
            'data': {}
        }
        self.save_memories()
        return memory['report_in_progress']
    
    def update_report(self, user_id, field, value):
        memory = self.get_user_memory(user_id)
        if memory['report_in_progress']:
            memory['report_in_progress']['data'][field] = value
            self.save_memories()
            return True
        return False
    
    def next_report_step(self, user_id):
        memory = self.get_user_memory(user_id)
        if memory['report_in_progress']:
            steps = ['title', 'description', 'image_decision', 'awaiting_image', 'analyzing', 'color', 'brand', 'location', 'date', 'confirm']
            current_step = memory['report_in_progress']['step']
            current_index = steps.index(current_step) if current_step in steps else -1
            
            if current_index < len(steps) - 1:
                memory['report_in_progress']['step'] = steps[current_index + 1]
                self.save_memories()
                return memory['report_in_progress']['step']
        return None
    
    def get_current_report(self, user_id):
        memory = self.get_user_memory(user_id)
        return memory.get('report_in_progress')
    
    def complete_report(self, user_id):
        memory = self.get_user_memory(user_id)
        report_data = memory.get('report_in_progress')
        memory['report_in_progress'] = None
        self.save_memories()
        return report_data
    
    def clear_old_conversations(self, days=7):
        cutoff = datetime.now() - timedelta(days=days)
        for user_id in list(self.memories.keys()):
            if self.memories[user_id]['last_interaction'] and self.memories[user_id]['last_interaction'] < cutoff:
                del self.memories[user_id]
        self.save_memories()

conversation_memory = ConversationMemory()

# ===========================================
# System Evaluation Metrics
# ===========================================
class SystemMetrics:
    def __init__(self):
        self.metrics_file = 'system_metrics.pkl'
        self.metrics = self.load_metrics()
    
    def load_metrics(self):
        try:
            if os.path.exists(self.metrics_file):
                with open(self.metrics_file, 'rb') as f:
                    return pickle.load(f)
        except:
            pass
        return {
            'total_reports': 0,
            'successful_matches': 0,
            'total_searches': 0,
            'total_claims': 0,
            'approved_claims': 0,
            'rejected_claims': 0,
            'ai_matches_found': 0,
            'user_satisfaction_ratings': [],
            'recovery_times': [],
            'daily_stats': {},
            'model_accuracy': {},
            'search_accuracy': []
        }
    
    def save_metrics(self):
        try:
            with open(self.metrics_file, 'wb') as f:
                pickle.dump(self.metrics, f)
        except:
            pass
    
    def track_report(self):
        self.metrics['total_reports'] += 1
        today = datetime.now().strftime('%Y-%m-%d')
        if today not in self.metrics['daily_stats']:
            self.metrics['daily_stats'][today] = {'reports': 0, 'matches': 0}
        self.metrics['daily_stats'][today]['reports'] = self.metrics['daily_stats'][today].get('reports', 0) + 1
        self.save_metrics()
    
    def track_match(self, lost_item_id, found_item_id, match_score):
        self.metrics['successful_matches'] += 1
        self.metrics['ai_matches_found'] += 1
        today = datetime.now().strftime('%Y-%m-%d')
        if today not in self.metrics['daily_stats']:
            self.metrics['daily_stats'][today] = {'reports': 0, 'matches': 0}
        self.metrics['daily_stats'][today]['matches'] = self.metrics['daily_stats'][today].get('matches', 0) + 1
        
        if 'match_scores' not in self.metrics:
            self.metrics['match_scores'] = []
        self.metrics['match_scores'].append(match_score)
        self.save_metrics()
    
    def track_search(self, query, results_count, user_clicked):
        self.metrics['total_searches'] += 1
        self.metrics['search_accuracy'].append({
            'timestamp': datetime.now(),
            'query': query,
            'results': results_count,
            'user_clicked': user_clicked
        })
        self.save_metrics()
    
    def track_claim(self, approved=True):
        self.metrics['total_claims'] += 1
        if approved:
            self.metrics['approved_claims'] += 1
        else:
            self.metrics['rejected_claims'] += 1
        self.save_metrics()
    
    def track_recovery_time(self, lost_date, found_date):
        if lost_date and found_date:
            if isinstance(lost_date, str):
                lost_date = datetime.strptime(lost_date, '%Y-%m-%d')
            if isinstance(found_date, str):
                found_date = datetime.strptime(found_date, '%Y-%m-%d')
            
            hours_diff = (found_date - lost_date).total_seconds() / 3600
            if hours_diff >= 0:
                self.metrics['recovery_times'].append(hours_diff)
                self.save_metrics()
    
    def track_user_satisfaction(self, rating, feedback=''):
        self.metrics['user_satisfaction_ratings'].append({
            'rating': rating,
            'feedback': feedback,
            'timestamp': datetime.now()
        })
        self.save_metrics()
    
    def track_model_accuracy(self, model_name, predictions, ground_truth):
        if model_name not in self.metrics['model_accuracy']:
            self.metrics['model_accuracy'][model_name] = {
                'total': 0,
                'correct': 0,
                'accuracy_history': []
            }
        
        correct = sum(1 for p, g in zip(predictions, ground_truth) if p == g)
        total = len(predictions)
        
        self.metrics['model_accuracy'][model_name]['total'] += total
        self.metrics['model_accuracy'][model_name]['correct'] += correct
        self.metrics['model_accuracy'][model_name]['accuracy_history'].append({
            'timestamp': datetime.now(),
            'accuracy': correct / total if total > 0 else 0
        })
        self.save_metrics()
    
    def get_recovery_rate(self):
        if self.metrics['total_reports'] == 0:
            return 0
        return (self.metrics['successful_matches'] / self.metrics['total_reports']) * 100
    
    def get_average_recovery_time(self):
        if not self.metrics['recovery_times']:
            return 0
        return sum(self.metrics['recovery_times']) / len(self.metrics['recovery_times'])
    
    def get_user_satisfaction_score(self):
        if not self.metrics['user_satisfaction_ratings']:
            return 0
        ratings = [r['rating'] for r in self.metrics['user_satisfaction_ratings']]
        return sum(ratings) / len(ratings)
    
    def get_model_accuracy(self, model_name):
        if model_name not in self.metrics['model_accuracy']:
            return 0
        acc = self.metrics['model_accuracy'][model_name]
        if acc['total'] == 0:
            return 0
        return (acc['correct'] / acc['total']) * 100
    
    def get_daily_stats(self, days=30):
        today = datetime.now()
        stats = []
        for i in range(days):
            date = (today - timedelta(days=i)).strftime('%Y-%m-%d')
            daily = self.metrics['daily_stats'].get(date, {'reports': 0, 'matches': 0})
            stats.append({
                'date': date,
                'reports': daily['reports'],
                'matches': daily['matches']
            })
        return stats

system_metrics = SystemMetrics()

# ===========================================
# Automated Match Engine
# ===========================================
class AutomatedMatchEngine:
    def __init__(self, app_instance):
        self.app = app_instance
        self.running = False
        self.last_run = None
    
    def start(self):
        if not self.running:
            self.running = True
            thread = threading.Thread(target=self._run_engine)
            thread.daemon = True
            thread.start()
            print("✓ Automated Match Engine started")
    
    def _run_engine(self):
        while self.running:
            try:
                with self.app.app_context():
                    self._find_all_matches()
                self.last_run = datetime.now()
                time.sleep(300)
            except Exception as e:
                print(f"Match engine error: {e}")
                time.sleep(60)
    
    def _find_all_matches(self):
        conn = get_db_connection()
        
        lost_items = conn.execute('''
            SELECT * FROM items 
            WHERE item_type = 'lost' AND status = 'active'
        ''').fetchall()
        
        found_items = conn.execute('''
            SELECT * FROM items 
            WHERE item_type = 'found' AND status = 'active'
        ''').fetchall()
        
        matches_found = 0
        
        for lost in lost_items:
            for found in found_items:
                existing = conn.execute('''
                    SELECT id FROM matches 
                    WHERE lost_item_id = ? AND found_item_id = ?
                ''', (lost['id'], found['id'])).fetchone()
                
                if existing:
                    continue
                
                score = calculate_match_score(lost, found)
                
                if score > 0.5:
                    conn.execute('''
                        INSERT INTO matches (lost_item_id, found_item_id, match_score, status)
                        VALUES (?, ?, ?, ?)
                    ''', (lost['id'], found['id'], score, 'pending'))
                    
                    matches_found += 1
                    
                    # Get user emails for notifications
                    lost_user = conn.execute('SELECT email FROM users WHERE id = ?', (lost['user_id'],)).fetchone()
                    found_user = conn.execute('SELECT email FROM users WHERE id = ?', (found['user_id'],)).fetchone()
                    
                    # Create in-app notifications
                    create_notification(
                        lost['user_id'], 
                        'Potential Match Found!',
                        f'We found a potential match for your lost item "{lost["title"]}"',
                        'match',
                        f'/item/{lost["id"]}',
                        {'match_score': score, 'found_item_id': found['id']}
                    )
                    
                    create_notification(
                        found['user_id'],
                        'Your Found Item May Belong to Someone',
                        f'The item you found "{found["title"]}" matches a lost report',
                        'match',
                        f'/item/{found["id"]}',
                        {'match_score': score, 'lost_item_id': lost['id']}
                    )
                    
                    # Send email notifications
                    if lost_user and lost_user['email']:
                        email_html = create_notification_email_template('match', {
                            'item_title': lost['title'],
                            'match_score': round(score * 100, 1),
                            'link': f'http://localhost:5001/item/{lost["id"]}'
                        })
                        send_email_notification(lost_user['email'], '🔍 Potential Match Found!', email_html)
                    
                    if found_user and found_user['email']:
                        email_html = create_notification_email_template('match', {
                            'item_title': found['title'],
                            'match_score': round(score * 100, 1),
                            'link': f'http://localhost:5001/item/{found["id"]}'
                        })
                        send_email_notification(found_user['email'], '🔍 Your Found Item Matches a Lost Report', email_html)
                    
                    system_metrics.track_match(lost['id'], found['id'], score)
        
        if matches_found > 0:
            print(f"✓ Match engine found {matches_found} new matches")
        
        conn.commit()
        conn.close()
    
    def stop(self):
        self.running = False
        print("✗ Automated Match Engine stopped")

match_engine = AutomatedMatchEngine(app)

# ===========================================
# AI Model Functions
# ===========================================
def extract_vit_features(image_path):
    if not vit_model or not vit_processor:
        return None
    try:
        image = Image.open(image_path).convert("RGB")
        inputs = vit_processor(images=image, return_tensors="pt")
        device = next(vit_model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = vit_model(**inputs)
            features = outputs.last_hidden_state[:, 0, :].cpu().numpy().flatten()
        
        return features.tolist()
    except Exception as e:
        print(f"ViT feature extraction error: {e}")
        return None

def extract_efficientnet_features(image_path):
    if not efficientnet_model:
        return None
    try:
        img = Image.open(image_path).convert('RGB')
        img = img.resize((224, 224))
        img_array = keras_image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        feature_model = tf.keras.Model(
            inputs=efficientnet_model.input,
            outputs=efficientnet_model.layers[-2].output
        )
        
        features = feature_model.predict(img_array, verbose=0)
        return features.flatten().tolist()
    except Exception as e:
        print(f"EfficientNet feature extraction error: {e}")
        return None

def detect_item_with_yolo(image_path):
    """Improved YOLO detection with better item categorization"""
    if not yolo_model:
        return None
    try:
        results = yolo_model(image_path)
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes:
                for box in boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    label = yolo_model.names[cls]
                    
                    # Lower confidence threshold for better detection
                    if conf > 0.3:
                        detections.append({
                            'item': label,
                            'confidence': conf,
                            'category': get_category_from_yolo_label(label)
                        })
        
        if detections:
            # Sort by confidence
            detections.sort(key=lambda x: x['confidence'], reverse=True)
            
            # Get the top detection
            top_detection = detections[0]
            
            # Enhance item name for better readability
            item_name = top_detection['item']
            
            # Map common YOLO labels to more user-friendly names
            friendly_names = {
                'cell phone': 'Smartphone',
                'laptop': 'Laptop',
                'backpack': 'Backpack',
                'handbag': 'Handbag',
                'book': 'Book',
                'bottle': 'Water Bottle',
                'cup': 'Coffee Cup',
                'umbrella': 'Umbrella',
                'tie': 'Tie',
                'suitcase': 'Suitcase',
                'mouse': 'Computer Mouse',
                'keyboard': 'Keyboard',
                'tv': 'Television',
                'remote': 'Remote Control',
                'clock': 'Clock',
                'watch': 'Watch',
                'scissors': 'Scissors'
            }
            
            if item_name in friendly_names:
                top_detection['item'] = friendly_names[item_name]
            
            return top_detection
        
        return None
    except Exception as e:
        print(f"YOLO detection error: {e}")
        return None

def get_category_from_yolo_label(label):
    category_map = {
        'cell phone': 'Electronics & Gadgets',
        'laptop': 'Electronics & Gadgets',
        'mouse': 'Electronics & Gadgets',
        'keyboard': 'Electronics & Gadgets',
        'tv': 'Electronics & Gadgets',
        'remote': 'Electronics & Gadgets',
        'book': 'Academic Materials',
        'backpack': 'Personal Items & Accessories',
        'handbag': 'Personal Items & Accessories',
        'suitcase': 'Personal Items & Accessories',
        'umbrella': 'Personal Items & Accessories',
        'tie': 'Clothing & Wearables',
        'shoe': 'Clothing & Wearables',
        'hat': 'Clothing & Wearables',
        'sports ball': 'Sports & Leisure',
        'skis': 'Sports & Leisure',
        'snowboard': 'Sports & Leisure',
        'baseball bat': 'Sports & Leisure',
        'baseball glove': 'Sports & Leisure',
        'skateboard': 'Sports & Leisure',
        'surfboard': 'Sports & Leisure',
        'tennis racket': 'Sports & Leisure',
        'bottle': 'Food & Kitchen',
        'wine glass': 'Food & Kitchen',
        'cup': 'Food & Kitchen',
        'fork': 'Food & Kitchen',
        'knife': 'Food & Kitchen',
        'spoon': 'Food & Kitchen',
        'bowl': 'Food & Kitchen',
    }
    return category_map.get(label.lower(), 'Miscellaneous')

def detect_color_with_opencv(image_path):
    """Improved color detection with better accuracy"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        # Convert to HSV
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Resize for faster processing
        hsv = cv2.resize(hsv, (200, 200))
        
        # Reshape to list of pixels
        pixels = hsv.reshape(-1, 3)
        
        # Use K-means to find dominant colors
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
        kmeans.fit(pixels)
        
        # Get the cluster centers (colors)
        centers = kmeans.cluster_centers_
        
        # Count pixels in each cluster
        labels = kmeans.labels_
        counts = np.bincount(labels)
        
        # Sort by frequency
        sorted_indices = np.argsort(counts)[::-1]
        
        # Get top 3 dominant colors
        dominant_colors = centers[sorted_indices[:3]]
        
        # Check each dominant color against color names
        for color_hsv in dominant_colors:
            h, s, v = color_hsv
            
            # Check against defined color ranges
            for color_name, (lower, upper) in COLOR_NAMES.items():
                lower_h, lower_s, lower_v = lower
                upper_h, upper_s, upper_v = upper
                
                # Handle hue wrap-around for red
                if color_name == 'red':
                    if (lower_h <= h <= upper_h) or (h >= 150 and h <= 180):
                        if lower_s <= s <= upper_s and lower_v <= v <= upper_v:
                            return color_name
                else:
                    if (lower_h <= h <= upper_h and 
                        lower_s <= s <= upper_s and 
                        lower_v <= v <= upper_v):
                        return color_name
            
            # Fallback logic for colors not in ranges
            if v < 50:
                return 'black'
            elif s < 30:
                if v > 200:
                    return 'white'
                elif v > 100:
                    return 'gray'
            
            # Hue-based fallback
            if 0 <= h < 10 or 150 <= h <= 180:
                return 'red'
            elif 10 <= h < 25:
                return 'orange'
            elif 25 <= h < 35:
                return 'yellow'
            elif 35 <= h < 85:
                return 'green'
            elif 85 <= h < 125:
                return 'blue'
            elif 125 <= h < 150:
                return 'purple'
        
        # If all else fails, return a default
        return 'unknown'
        
    except Exception as e:
        print(f"OpenCV color detection error: {e}")
        return None

def detect_brand_with_clip(image_path):
    if not clip_model or not clip_processor:
        return None
    try:
        image = Image.open(image_path).convert("RGB")
        inputs = clip_processor(
            text=COMMON_BRANDS,
            images=image,
            return_tensors="pt",
            padding=True
        )
        
        device = next(clip_model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = clip_model(**inputs)
        
        logits_per_image = outputs.logits_per_image
        probs = logits_per_image.softmax(dim=1)
        
        top_probs, top_indices = probs.topk(3, dim=1)
        
        top_brands = []
        for i in range(3):
            brand_idx = top_indices[0][i].item()
            brand_name = COMMON_BRANDS[brand_idx]
            confidence = top_probs[0][i].item()
            
            if confidence > 0.1:
                top_brands.append({
                    'brand': brand_name,
                    'confidence': confidence
                })
        
        return top_brands if top_brands else None
    except Exception as e:
        print(f"CLIP brand detection error: {e}")
        return None

def analyze_image_for_autofill(image_path):
    """Analyze image and return suggestions for autofill with improved detection"""
    suggestions = {
        'item_name': None,
        'category': None,
        'color': None,
        'brand': None,
        'confidence_scores': {}
    }
    print(f"🔍 Analyzing image: {image_path}")
    
    # 1. Detect item with YOLO (most reliable for object detection)
    yolo_result = detect_item_with_yolo(image_path)
    if yolo_result:
        suggestions['item_name'] = yolo_result['item'].title()
        suggestions['category'] = yolo_result['category']
        suggestions['confidence_scores']['yolo'] = yolo_result['confidence']
        print(f"✅ YOLO detected: {yolo_result['item']} (conf: {yolo_result['confidence']:.2f})")
    
    # 2. Detect color with OpenCV (using improved color detection)
    color_result = detect_color_with_opencv(image_path)
    if color_result:
        suggestions['color'] = color_result.title()
        suggestions['confidence_scores']['color'] = 0.85
        print(f"✅ OpenCV detected color: {color_result}")
    
    # 3. Detect brand with CLIP (if available)
    if clip_model and clip_processor:
        brand_results = detect_brand_with_clip(image_path)
        if brand_results:
            suggestions['brand'] = brand_results[0]['brand']
            suggestions['confidence_scores']['clip'] = brand_results[0]['confidence']
            print(f"✅ CLIP detected brand: {brand_results[0]['brand']} (conf: {brand_results[0]['confidence']:.2f})")
    
    # 4. If no brand detected by CLIP, try to infer from item name
    if not suggestions['brand'] and suggestions['item_name']:
        # Common brand prefixes in item names
        item_name_lower = suggestions['item_name'].lower()
        for brand in COMMON_BRANDS:
            if brand.lower() in item_name_lower:
                suggestions['brand'] = brand
                suggestions['confidence_scores']['inferred'] = 0.6
                print(f"✅ Inferred brand from name: {brand}")
                break
    
    # 5. If no category detected, infer from item name
    if not suggestions['category'] and suggestions['item_name']:
        item_name_lower = suggestions['item_name'].lower()
        # Map common items to categories
        category_map = {
            'phone': 'Electronics & Gadgets',
            'smartphone': 'Electronics & Gadgets',
            'iphone': 'Electronics & Gadgets',
            'samsung': 'Electronics & Gadgets',
            'laptop': 'Electronics & Gadgets',
            'notebook': 'Electronics & Gadgets',
            'tablet': 'Electronics & Gadgets',
            'ipad': 'Electronics & Gadgets',
            'charger': 'Electronics & Gadgets',
            'headphone': 'Electronics & Gadgets',
            'earbud': 'Electronics & Gadgets',
            'book': 'Academic Materials',
            'textbook': 'Academic Materials',
            'notebook': 'Academic Materials',
            'pen': 'Academic Materials',
            'wallet': 'Personal Items & Accessories',
            'purse': 'Personal Items & Accessories',
            'bag': 'Personal Items & Accessories',
            'backpack': 'Personal Items & Accessories',
            'key': 'Personal Items & Accessories',
            'jacket': 'Clothing & Wearables',
            'hoodie': 'Clothing & Wearables',
            'shirt': 'Clothing & Wearables',
            'shoe': 'Clothing & Wearables',
            'hat': 'Clothing & Wearables',
            'id': 'Documents & IDs',
            'card': 'Documents & IDs',
            'passport': 'Documents & IDs',
            'watch': 'Accessories',
            'glasses': 'Accessories',
            'sunglasses': 'Accessories',
            'ball': 'Sports & Leisure',
            'racket': 'Sports & Leisure',
            'bottle': 'Food & Kitchen',
            'cup': 'Food & Kitchen'
        }
        
        for keyword, cat in category_map.items():
            if keyword in item_name_lower:
                suggestions['category'] = cat
                print(f"✅ Inferred category from name: {cat}")
                break
    
    # 6. Extract features for future matching (always do this)
    try:
        vit_features = extract_vit_features(image_path)
        if vit_features:
            suggestions['vit_features'] = vit_features
        
        efficientnet_features = extract_efficientnet_features(image_path)
        if efficientnet_features:
            suggestions['efficientnet_features'] = efficientnet_features
    except Exception as e:
        print(f"Feature extraction error: {e}")
    
    return suggestions

# Custom Jinja2 filters
@app.template_filter('fromjson')
def from_json_filter(value):
    try:
        if isinstance(value, str):
            value = value.replace("'", '"')
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return []

@app.template_filter('datetimeformat')
def datetimeformat_filter(value, format='%Y-%m-%d %H:%M'):
    if not value:
        return 'N/A'
    if isinstance(value, str):
        try:
            dt = datetime.strptime(value, '%Y-%m-%d %H:%M:%S')
        except:
            try:
                dt = datetime.strptime(value, '%Y-%m-%d')
            except:
                return value
    else:
        dt = value
    return dt.strftime(format)

def get_time_ago(timestamp):
    now = datetime.now()
    if isinstance(timestamp, str):
        try:
            timestamp = datetime.strptime(timestamp, '%Y-%m-%d %H:%M:%S')
        except:
            timestamp = datetime.strptime(timestamp, '%Y-%m-%d')
    diff = now - timestamp
    
    if diff.days > 365:
        years = diff.days // 365
        return f"{years} year{'s' if years > 1 else ''} ago"
    elif diff.days > 30:
        months = diff.days // 30
        return f"{months} month{'s' if months > 1 else ''} ago"
    elif diff.days > 0:
        return f"{diff.days} day{'s' if diff.days > 1 else ''} ago"
    elif diff.seconds > 3600:
        hours = diff.seconds // 3600
        return f"{hours} hour{'s' if hours > 1 else ''} ago"
    elif diff.seconds > 60:
        minutes = diff.seconds // 60
        return f"{minutes} minute{'s' if minutes > 1 else ''} ago"
    else:
        return "Just now"

# Database connection helper
def get_db_connection():
    conn = sqlite3.connect('lostfound.db')
    conn.row_factory = sqlite3.Row
    return conn

# Initialize database
def init_db():
    with app.app_context():
        conn = get_db_connection()
        with app.open_resource('schema.sql', mode='r') as f:
            conn.executescript(f.read())
        conn.commit()
        
        # IMPORTANT: Create admin user using credentials from config.py
        admin_hash = generate_password_hash(config.ADMIN_PASSWORD_RAW)
        print(f"Creating/updating admin user: {config.ADMIN_USERNAME}")
        
        try:
            # First delete any existing admin to ensure clean creation
            conn.execute('DELETE FROM users WHERE username = ?', (config.ADMIN_USERNAME,))
            
            # Create fresh admin
            conn.execute('''
                INSERT INTO users (username, email, password, role, is_premium) 
                VALUES (?, ?, ?, ?, ?)
            ''', (config.ADMIN_USERNAME, config.ADMIN_EMAIL, admin_hash, 'admin', 1))
            
            conn.commit()
            print(f"✓ Admin user '{config.ADMIN_USERNAME}' created/updated")
        except Exception as e:
            print(f"Error creating admin: {e}")
            conn.rollback()
            import traceback
            traceback.print_exc()
        finally:
            conn.close()

# File upload helper
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def save_file(file):
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        unique_filename = f"{uuid.uuid4().hex}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        return unique_filename
    return None

# AI Functions
def extract_image_features(img_path):
    try:
        img = Image.open(img_path).convert('RGB')
        img = img.resize((224, 224))
        img_array = keras_image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        features = {}
        
        if img_model:
            predictions = img_model.predict(img_array, verbose=0)
            decoded_predictions = decode_predictions(predictions, top=3)[0]
            
            feature_model = tf.keras.Model(inputs=img_model.input, 
                                          outputs=img_model.layers[-2].output)
            mobilenet_features = feature_model.predict(img_array, verbose=0)
            features['mobilenet_embedding'] = mobilenet_features.flatten().tolist()
            features['predictions'] = decoded_predictions
            features['category'] = decoded_predictions[0][1] if decoded_predictions else 'unknown'
        
        if efficientnet_model:
            efficientnet_features = extract_efficientnet_features(img_path)
            if efficientnet_features:
                features['efficientnet_embedding'] = efficientnet_features
        
        if vit_model:
            vit_features = extract_vit_features(img_path)
            if vit_features:
                features['vit_embedding'] = vit_features
        
        img_cv = cv2.imread(img_path)
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        img_cv = cv2.resize(img_cv, (100, 100))
        pixels = img_cv.reshape(-1, 3)
        
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        kmeans.fit(pixels)
        colors = kmeans.cluster_centers_
        features['colors'] = colors.tolist()
        
        return features
    except Exception as e:
        print(f"Error in image feature extraction: {e}")
        return None

def extract_item_info_from_text(text):
    item_info = {
        'category': 'other',
        'color': '',
        'brand': '',
        'location': ''
    }
    categories = {
        'phone': 'electronics',
        'laptop': 'electronics',
        'tablet': 'electronics',
        'charger': 'electronics',
        'headphone': 'electronics',
        'earbud': 'electronics',
        'wallet': 'personal',
        'purse': 'personal',
        'bag': 'personal',
        'backpack': 'personal',
        'key': 'personal',
        'id': 'documents',
        'card': 'documents',
        'book': 'academic',
        'notebook': 'academic',
        'pen': 'academic',
        'glasses': 'accessories',
        'sunglasses': 'accessories',
        'watch': 'accessories',
        'jacket': 'clothing',
        'hoodie': 'clothing',
        'hat': 'clothing',
        'scarf': 'clothing'
    }
    
    colors = ['black', 'white', 'red', 'blue', 'green', 'yellow', 'purple', 
              'pink', 'orange', 'brown', 'gray', 'silver', 'gold', 'maroon',
              'navy', 'teal', 'burgundy', 'beige', 'khaki']
    
    brands = ['apple', 'samsung', 'dell', 'hp', 'lenovo', 'sony', 'bose',
              'nike', 'adidas', 'puma', 'rayban', 'oakley', 'guess',
              'fossil', 'casio', 'timberland', 'north face']
    
    text_lower = text.lower()
    
    for keyword, category in categories.items():
        if keyword in text_lower:
            item_info['category'] = category
            break
    
    for color in colors:
        if color in text_lower:
            item_info['color'] = color
            break
    
    for brand in brands:
        if brand in text_lower:
            item_info['brand'] = brand.title()
            break
    
    locations = ['library', 'cafeteria', 'cafe', 'classroom', 'lab', 'dorm',
                'hostel', 'gym', 'pool', 'parking', 'auditorium', 'quad']
    
    for location in locations:
        if location in text_lower:
            item_info['location'] = location.title()
            break
    
    return item_info

# NEW: Category detection function like report page
def detect_category_from_title(title):
    """Auto-detect category from title like the report page"""
    title_lower = title.lower().strip()
    
    category_map = {
        'Electronics & Gadgets': ['laptop', 'computer', 'tablet', 'phone', 'iphone', 'samsung', 'google', 'charger', 
                                  'headphone', 'earbud', 'camera', 'smartwatch', 'tablet', 'ipad', 'macbook', 'usb', 
                                  'hard drive', 'ssd', 'mouse', 'keyboard', 'monitor', 'tv', 'remote', 'speaker'],
        'Personal Items & Accessories': ['wallet', 'purse', 'bag', 'backpack', 'keys', 'keychain', 'glasses', 
                                        'sunglasses', 'watch', 'jewelry', 'necklace', 'ring', 'earrings', 'bracelet',
                                        'umbrella', 'lanyard', 'id holder'],
        'Clothing & Wearables': ['shirt', 't-shirt', 'jacket', 'hoodie', 'sweater', 'pants', 'jeans', 'shoe', 
                                'sneaker', 'boot', 'hat', 'cap', 'scarf', 'glove', 'sock', 'coat', 'blazer',
                                'dress', 'skirt', 'uniform'],
        'Academic Materials': ['book', 'textbook', 'notebook', 'pen', 'pencil', 'highlighter', 'marker', 'eraser',
                              'calculator', 'ruler', 'folder', 'binder', 'paper', 'notes', 'study guide',
                              'lab manual', 'course pack', 'syllabus'],
        'Documents & IDs': ['id', 'identification', 'passport', 'driver license', 'license', 'student id', 
                           'credit card', 'debit card', 'insurance card', 'social security', 'birth certificate',
                           'diploma', 'certificate', 'transcript'],
        'Sports & Leisure': ['ball', 'racket', 'bike', 'bicycle', 'helmet', 'skateboard', 'scooter', 'frisbee',
                            'water bottle', 'gym bag', 'duffel bag', 'yoga mat', 'jump rope', 'weights',
                            'bat', 'glove', 'cleats'],
        'Food & Kitchen': ['bottle', 'lunchbox', 'lunch bag', 'cup', 'mug', 'thermos', 'container', 'tupperware',
                          'water bottle', 'coffee mug', 'flask'],
        'Miscellaneous': []
    }
    
    for category, keywords in category_map.items():
        for keyword in keywords:
            if keyword in title_lower:
                return category
    
    return 'Miscellaneous'

# NEW: Start report conversation function
def start_report_conversation(user_id, user_name, item_type, initial_input=None):
    """Start a new report with optional initial input"""
    report = conversation_memory.start_report(user_id, item_type)
    
    # If there's initial input (e.g., "I lost my black wallet"), try to extract info
    if initial_input:
        detected_category = detect_category_from_title(initial_input)
        conversation_memory.update_report(user_id, 'category', detected_category)
        
        detected_info = extract_item_info_from_text(initial_input)
        if detected_info['color']:
            conversation_memory.update_report(user_id, 'color', detected_info['color'])
        if detected_info['brand']:
            conversation_memory.update_report(user_id, 'brand', detected_info['brand'])
        if detected_info['location']:
            conversation_memory.update_report(user_id, 'location', detected_info['location'])
    
    response = f"I'll help you report that {item_type} item, {user_name}!\n\n"
    response += "**What is the title/name of the item?**\n"
    response += "(e.g., 'Mathematics Textbook', 'Black Wallet', 'iPhone 13')\n\n"
    response += "💡 **Tip:** Be specific - it helps our AI detect the category automatically!"
    
    return response

# UPDATED: handle_report_conversation function
def handle_report_conversation(user_input, user_id, user_name, current_report):
    step = current_report['step']
    item_type = current_report['item_type']
    data = current_report['data']
    user_input_lower = user_input.lower().strip()
    
    # Enhanced category detection from title (like report page)
    if step == 'title':
        # Auto-detect category from title
        detected_category = detect_category_from_title(user_input)
        conversation_memory.update_report(user_id, 'category', detected_category)
        
        # Also try to detect color and brand from title as fallback
        detected_info = extract_item_info_from_text(user_input)
        if detected_info['color']:
            conversation_memory.update_report(user_id, 'color', detected_info['color'])
        if detected_info['brand']:
            conversation_memory.update_report(user_id, 'brand', detected_info['brand'])
    
    responses = {
        'title': {
            'question': f"**Great! Now, please describe the item in detail, {user_name}:**\n\n"
                       f"• What does it look like?\n"
                       f"• Any unique features or marks?\n"
                       f"• What's inside (if applicable)?\n\n"
                       f"💡 **Example:** 'Black leather wallet with silver buckle, contains 2 credit cards and student ID'",
            'next_step': 'description'
        },
        'description': {
            'question': f"**Thanks! Based on your title, I've detected the category as: {data.get('category', 'Miscellaneous')}**\n\n"
                       f"Would you like to upload an image for AI detection of color and brand? 📸\n\n"
                       f"• **Click the 📎 paperclip icon to upload an image**\n"
                       f"• **Type 'skip' to enter color/brand manually**\n"
                       f"• **Type 'no image' if you don't have an image**\n\n"
                       f"**Note:** Images help our AI detect colors and brands automatically!",
            'next_step': 'image_decision'
        },
        'image_decision': {
            'question': f"**Please upload your image or type 'skip' to continue without image.**",
            'next_step': 'awaiting_image'
        },
        'awaiting_image': {
            'question': f"**Image uploaded! Analyzing with AI...** 🔍",
            'next_step': 'analyzing'
        },
        'analyzing': {
            'question': f"**AI Analysis Complete!** ✨\n\n"
                       f"**Detected Color:** {data.get('ai_color', 'Not detected')}\n"
                       f"**Detected Brand:** {data.get('ai_brand', 'Not detected')}\n\n"
                       f"If these are correct, they'll be used. You can also manually enter them.\n\n"
                       f"**What's the main color?** (or press Enter to use detected color)",
            'next_step': 'color'
        },
        'color': {
            'question': f"**What's the main color?**\n\n"
                       f"🎨 **Examples:** black, white, red, blue, green, silver, gold, brown, multi-colored\n\n"
                       f"**Type the color(s):**",
            'next_step': 'brand'
        },
        'brand': {
            'question': f"**Do you know the brand?**\n\n"
                       f"🏷️ **Examples:** Apple, Samsung, Nike, Unknown\n\n"
                       f"**Type the brand or 'unknown':**",
            'next_step': 'location'
        },
        'location': {
            'question': f"**Where was it {'lost' if item_type == 'lost' else 'found'}?**\n\n"
                       f"📍 **Examples:** Library, Cafeteria, Classroom, Dorm, Gym\n\n"
                       f"**Specify the location:**",
            'next_step': 'date'
        },
        'date': {
            'question': f"**When was it {'lost' if item_type == 'lost' else 'found'}?**\n\n"
                       f"📅 **Format:** YYYY-MM-DD (e.g., {datetime.now().strftime('%Y-%m-%d')})\n"
                       f"**Or:** 'today', 'yesterday', '2 days ago'\n\n"
                       f"**Provide the date:**",
            'next_step': 'confirm'
        },
        'confirm': {
            'question': f"**Almost done! Here's your summary, {user_name}:**\n\n"
                       f"━━━━━━━━━━━━━━━━━━━━━━\n"
                       f"**Item Type:** {item_type.title()}\n"
                       f"**Title:** {data.get('title', 'Not specified')}\n"
                       f"**Description:** {data.get('description', 'Not specified')[:100]}...\n"
                       f"**Category:** {data.get('category', 'Not specified')}\n"
                       f"**Color:** {data.get('color', 'Not specified')}\n"
                       f"**Brand:** {data.get('brand', 'Not specified')}\n"
                       f"**Location:** {data.get('location', 'Not specified')}\n"
                       f"**Date:** {data.get('date', 'Not specified')}\n"
                       f"**Image:** {'✅ Uploaded' if data.get('image_filename') else '❌ No image'}\n"
                       f"━━━━━━━━━━━━━━━━━━━━━━\n\n"
                       f"**Is everything correct?**\n\n"
                       f"Click the **✓ Submit** button below to confirm, or type:\n"
                       f"• 'edit title' - Change title\n"
                       f"• 'edit description' - Change description\n"
                       f"• 'edit color' - Change color\n"
                       f"• 'edit brand' - Change brand\n"
                       f"• 'edit location' - Change location\n"
                       f"• 'edit date' - Change date\n"
                       f"• 'edit category' - Change category\n"
                       f"• 'upload image' - Add/change image\n"
                       f"• 'no' - Restart report",
            'next_step': 'submit'
        }
    }
    
    if user_input_lower in ['cancel', 'stop', 'nevermind', 'quit']:
        conversation_memory.complete_report(user_id)
        response = f"Report cancelled, {user_name}. How else can I help you?"
        conversation_memory.add_message(user_id, 'assistant', response)
        return response
    
    # Handle edit commands during confirmation
    if step == 'confirm':
        if user_input_lower.startswith('edit '):
            field_to_edit = user_input_lower.replace('edit ', '').strip()
            valid_fields = ['title', 'description', 'color', 'brand', 'location', 'date', 'category']
            
            if field_to_edit in valid_fields:
                # Store current data and set step to edit mode
                conversation_memory.update_report(user_id, 'editing_field', field_to_edit)
                conversation_memory.update_report(user_id, 'step', field_to_edit)
                response = f"**Editing {field_to_edit}**\n\nPlease enter the new {field_to_edit}:"
                conversation_memory.add_message(user_id, 'assistant', response)
                return response
            else:
                response = f"Invalid field. You can edit: {', '.join(valid_fields)}"
                conversation_memory.add_message(user_id, 'assistant', response)
                return response
        
        elif user_input_lower == 'upload image':
            conversation_memory.update_report(user_id, 'step', 'image_decision')
            response = "Please upload an image using the 📎 paperclip icon."
            conversation_memory.add_message(user_id, 'assistant', response)
            return response
    
    if step == 'image_decision':
        if user_input_lower in ['skip', 'no image', 'none', 'no']:
            conversation_memory.update_report(user_id, 'image_filename', None)
            next_step = 'color'
            response = responses[next_step]['question']
            conversation_memory.add_message(user_id, 'assistant', response)
            return response
    
    if step != 'confirm' and step not in ['image_decision', 'awaiting_image', 'analyzing']:
        conversation_memory.update_report(user_id, step, user_input)
    
    if step == 'date':
        today = datetime.now()
        
        if user_input_lower == 'today':
            formatted_date = today.strftime('%Y-%m-%d')
        elif user_input_lower == 'yesterday':
            formatted_date = (today - timedelta(days=1)).strftime('%Y-%m-%d')
        elif 'day ago' in user_input_lower:
            try:
                days = int(re.search(r'(\d+)', user_input_lower).group(1))
                formatted_date = (today - timedelta(days=days)).strftime('%Y-%m-%d')
            except:
                formatted_date = user_input
        else:
            formatted_date = user_input
        
        conversation_memory.update_report(user_id, 'date', formatted_date)
    
    # Special handling for color field - use AI detected color as default
    if step == 'color' and not user_input and data.get('ai_color'):
        conversation_memory.update_report(user_id, 'color', data['ai_color'])
    
    # Special handling for brand field - use AI detected brand as default
    if step == 'brand' and not user_input and data.get('ai_brand'):
        conversation_memory.update_report(user_id, 'brand', data['ai_brand'])
    
    next_step = conversation_memory.next_report_step(user_id)
    
    if next_step in responses:
        response = responses[next_step]['question']
        conversation_memory.add_message(user_id, 'assistant', response)
        return response
    
    response = f"I'm ready to continue with your report, {user_name}. What's next?"
    conversation_memory.add_message(user_id, 'assistant', response)
    return response

# UPDATED: chatbot_response function (replace the relevant sections)
def chatbot_response(user_input, user_id=None, username=None):
    user_input_lower = user_input.lower().strip()
    conversation_memory.add_message(user_id, 'user', user_input)
    
    user_name = username or "there"
    context = conversation_memory.get_context(user_id, max_messages=5)
    current_report = conversation_memory.get_current_report(user_id)
    
    if current_report:
        return handle_report_conversation(user_input, user_id, user_name, current_report)
    
    if user_input_lower in ['yes', 'yeah', 'y', 'sure', 'ok', 'okay', 'alright']:
        if context and len(context) >= 2:
            last_ai_msg = None
            for msg in reversed(context):
                if msg['role'] == 'assistant':
                    last_ai_msg = msg['content'].lower()
                    break
            
            if last_ai_msg and 'report' in last_ai_msg and 'lost' in last_ai_msg:
                response = start_report_conversation(user_id, user_name, 'lost', user_input)
                conversation_memory.add_message(user_id, 'assistant', response)
                return response
            
            elif last_ai_msg and 'report' in last_ai_msg and 'found' in last_ai_msg:
                response = start_report_conversation(user_id, user_name, 'found', user_input)
                conversation_memory.add_message(user_id, 'assistant', response)
                return response
        
        response = f"Great! What would you like to do, {user_name}?\n\n"
        response += "You can:\n"
        response += "• Report a lost or found item\n"
        response += "• Search for items\n"
        response += "• Ask for help with the system"
        conversation_memory.add_message(user_id, 'assistant', response)
        return response
    
    if any(phrase in user_input_lower for phrase in ['report lost', 'lost report', 'i lost my', 'i lost a', 'i lost the', 'lost my']):
        response = start_report_conversation(user_id, user_name, 'lost', user_input)
        conversation_memory.add_message(user_id, 'assistant', response)
        return response
    
    elif any(phrase in user_input_lower for phrase in ['report found', 'found report', 'i found a', 'i found the', 'found a']):
        response = start_report_conversation(user_id, user_name, 'found', user_input)
        conversation_memory.add_message(user_id, 'assistant', response)
        return response
    
    # Response patterns (keep the rest of the function unchanged)
    response_patterns = {
        r'^(hi|hello|hey|greetings|good morning|good afternoon|good evening)$': [
            f"Hello {user_name}! 👋 I'm your AI assistant for the Campus Recovery Network.\n\n"
            f"I can help you:\n"
            f"📝 **Report items** - Just say 'report lost item' or 'report found item'\n"
            f"🔍 **Search items** - Find lost or found items\n"
            f"✅ **Claim items** - Claim items that belong to you\n"
            f"🚀 **Navigate** - Help using the system\n\n"
            f"Try saying: 'I lost my phone' or 'How do I report a found item?'",
            
            f"Hi {user_name}! 😊 I'm here to help you with lost and found items.\n\n"
            f"**Quick start:**\n"
            f"• Say 'report lost item' to report something you lost\n"
            f"• Say 'report found item' to report something you found\n"
            f"• Ask 'how do I search?' for help finding items\n"
            f"• Ask 'how do claims work?' to learn about claiming\n\n"
            f"What can I help you with today?"
        ],
        
        r'^report lost item$|^report a lost item$': [
            f"I can help you report a lost item, {user_name}! Let's start.\n\n"
            f"**What is the title/name of the item you lost?**\n"
            f"(e.g., 'iPhone 13', 'Black Wallet', 'Mathematics Textbook')\n\n"
            f"💡 **Be specific for better AI matching!**",
        ],
        
        r'^report found item$|^report a found item$': [
            f"Thank you for being honest, {user_name}! Let's report that found item.\n\n"
            f"**What is the item you found?**\n"
            f"(e.g., 'Blue Backpack', 'Samsung Phone', 'Set of Keys')\n\n"
            f"🔍 **Clear descriptions help the owner identify it!**",
        ],
        
        r'help|assist|support|how.*use|how.*work': [
            f"I'm here to help you {user_name}! Here's what I can do:\n\n"
            "**📝 Report Items** - Guide you through reporting lost/found items\n"
            "**🔍 Search Items** - Help you find items using search features\n"
            "**✅ Claim Items** - Explain how to claim items that are yours\n"
            "**🔔 Notifications** - Tell you about alerts and updates\n"
            "**💎 Premium Features** - Explain premium benefits\n\n"
            f"**Just say what you need help with, {user_name}!**",
        ],
        
        r'search|look for|find.*item|looking for': [
            f"To search for items, {user_name}:\n"
            "1. Go to the **Search** page from the main menu\n"
            "2. Use keywords, category, or location filters\n"
            "3. Our AI will show relevant matches\n\n"
            f"**Pro Tip:** Search for specific items like 'black wallet library' or 'iphone cafeteria'.",
        ],
        
        r'claim|my item|belongs to me|that.s mine': [
            f"To claim an item, {user_name}:\n"
            "1. Find the item in search results\n"
            "2. Click **'Claim This Item'**\n"
            "3. Provide proof (description, photos, receipts)\n"
            "4. Wait for owner/admin approval\n"
            "5. Get notified when approved!\n\n"
            f"**Important:** Provide as much detail as possible to prove ownership.",
        ],
        
        r'notification|alert|update|notified': [
            f"Your notifications, {user_name}, keep you updated on:\n"
            "🔔 New matches for your lost items\n"
            "📝 Claims on your found items\n"
            "✅ Status updates on your reports\n"
            "📢 System announcements\n\n"
            "Click the bell icon to view notifications.",
        ],
        
        r'premium|upgrade|features|benefits|payment': [
            f"As a premium user, {user_name}, you get:\n\n"
            "🚀 **Priority matching** - Your items get matched first\n"
            "📱 **Instant notifications** - Email/SMS alerts\n"
            "🔍 **Advanced search** - Save searches, get alerts\n"
            "📊 **Analytics** - See hotspots and trends\n"
            "👑 **Premium badge** - Verified status\n\n"
            "💵 Only $9.99/month!",
        ],
        
        r'thank|thanks|appreciate|grateful': [
            f"You're welcome, {user_name}! 😊 Happy to help. Let me know if you need anything else.",
            f"Glad I could help, {user_name}! 🤗 Don't hesitate to ask if you have more questions.",
        ],
        
        r'bye|goodbye|see you|farewell|exit|quit': [
            f"Goodbye, {user_name}! 👋 Hope you find what you're looking for!",
            f"See you later, {user_name}! 😊 Come back if you need help.",
        ],
        
        r'phone|laptop|tablet|charger|headphone|electronic': [
            f"Ah, an electronic item! {user_name}, for electronics:\n\n"
            "**Important details to include:**\n"
            "• Brand and model\n"
            "• Color and condition\n"
            "• Any unique marks/scratches\n"
            "• Serial number (if available)\n"
            "• Accessories included\n\n"
            f"Ready to report this electronic item, {user_name}?",
        ],
        
        r'book|notebook|textbook|academic': [
            f"Academic items are common on campus, {user_name}!\n\n"
            "**Helpful details:**\n"
            "• Title and author\n"
            "• Course name/number\n"
            "• Your name inside\n"
            "• Edition and condition\n"
            "• Any notes/highlights\n\n"
            f"Say 'report lost book' to start reporting.",
        ],
        
        r'wallet|purse|bag|backpack': [
            f"For wallets/bags, {user_name}:\n\n"
            "**Key details:**\n"
            "• Color and material\n"
            "• Brand\n"
            "• Contents inside\n"
            "• Unique features\n"
            "• Size/dimensions\n\n"
            f"Say 'report lost wallet' to start reporting.",
        ]
    }
    
    for pattern, responses_list in response_patterns.items():
        if re.search(pattern, user_input_lower, re.IGNORECASE):
            response = random.choice(responses_list)
            conversation_memory.add_message(user_id, 'assistant', response)
            return response
    
    response = f"I'm here to help you with lost and found items, {user_name}.\n\n"
    response += "**You can:**\n"
    response += "• Say 'report lost item' to report something you lost\n"
    response += "• Say 'report found item' to report something you found\n"
    response += "• Say 'help' for assistance with the system\n"
    response += "• Ask about searching, claiming, or notifications\n\n"
    response += "**Examples:**\n"
    response += "• 'I lost my black wallet'\n"
    response += "• 'How do I search for items?'\n"
    response += "• 'Report found phone'"
    conversation_memory.add_message(user_id, 'assistant', response)
    return response

def submit_chat_report(user_id, report_data):
    if not report_data:
        return False
    try:
        conn = get_db_connection()
        
        item_type = report_data['item_type']
        data = report_data['data']
        
        date_lost_found = data.get('date', datetime.now().strftime('%Y-%m-%d'))
        
        cursor = conn.execute('''
            INSERT INTO items (user_id, item_type, title, description, location, 
                             date_lost_found, item_category, color, brand, status, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (user_id, item_type, 
              data.get('title', 'Unknown Item'),
              data.get('description', 'No description provided'),
              data.get('location', 'Unknown location'),
              date_lost_found,
              data.get('category', 'other'),
              data.get('color', ''),
              data.get('brand', ''),
              'active',
              'chat'))
        
        item_id = cursor.lastrowid
        
        system_metrics.track_report()
        
        create_notification(
            user_id,
            f"Item Report Submitted",
            f"Your {item_type} item '{data.get('title', 'Unknown')}' has been reported successfully!",
            'success',
            f'/item/{item_id}',
            {'item_id': item_id, 'item_type': item_type}
        )
        
        conn.commit()
        conn.close()
        
        print(f"✓ Chat report submitted: Item {item_id} by user {user_id}")
        return True
    except Exception as e:
        print(f"Error submitting chat report: {e}")
        return False

def create_notification(user_id, title, message, type='info', link=None, metadata=None):
    """Create notification in database - ensures notifications appear on notification page"""
    conn = get_db_connection()
    try:
        conn.execute('''
            INSERT INTO notifications (user_id, title, message, type, link, metadata, is_read)
            VALUES (?, ?, ?, ?, ?, ?, 0)
        ''', (user_id, title, message, type, link, json.dumps(metadata) if metadata else None))
        conn.commit()
        print(f"✓ Notification created for user {user_id}: {title}")
        return True
    except Exception as e:
        print(f"Error creating notification: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        conn.close()

def get_user_notifications(user_id, limit=20, unread_only=False):
    conn = get_db_connection()
    try:
        query = '''
            SELECT * FROM notifications
            WHERE user_id = ?
        '''
        params = [user_id]
        
        if unread_only:
            query += ' AND is_read = 0'
        
        query += ' ORDER BY created_at DESC LIMIT ?'
        params.append(limit)
        
        notifications = conn.execute(query, params).fetchall()
        return notifications
    except Exception as e:
        print(f"Error getting notifications: {e}")
        return []
    finally:
        conn.close()

def mark_notification_read(notification_id, user_id=None):
    conn = get_db_connection()
    try:
        if user_id:
            conn.execute('''
                UPDATE notifications
                SET is_read = 1
                WHERE id = ? AND user_id = ?
            ''', (notification_id, user_id))
        else:
            conn.execute('''
                UPDATE notifications
                SET is_read = 1
                WHERE id = ?
            ''', (notification_id,))
        conn.commit()
        return True
    except Exception as e:
        print(f"Error marking notification as read: {e}")
        return False
    finally:
        conn.close()

def mark_all_notifications_read(user_id):
    conn = get_db_connection()
    try:
        conn.execute('''
            UPDATE notifications
            SET is_read = 1
            WHERE user_id = ? AND is_read = 0
        ''', (user_id,))
        conn.commit()
        return True
    except Exception as e:
        print(f"Error marking all notifications as read: {e}")
        return False
    finally:
        conn.close()

def delete_notification(notification_id, user_id):
    conn = get_db_connection()
    try:
        conn.execute('''
            DELETE FROM notifications
            WHERE id = ? AND user_id = ?
        ''', (notification_id, user_id))
        conn.commit()
        return True
    except Exception as e:
        print(f"Error deleting notification: {e}")
        return False
    finally:
        conn.close()

def get_unread_count(user_id):
    conn = get_db_connection()
    try:
        count = conn.execute('''
            SELECT COUNT(*) as count FROM notifications
            WHERE user_id = ? AND is_read = 0
        ''', (user_id,)).fetchone()['count']
        return count
    except Exception as e:
        print(f"Error getting unread count: {e}")
        return 0
    finally:
        conn.close()

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in first.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in first.', 'warning')
            return redirect(url_for('login'))
        conn = get_db_connection()
        user = conn.execute('SELECT role FROM users WHERE id = ?', 
                           (session['user_id'],)).fetchone()
        conn.close()
        
        if user and user['role'] != 'admin':
            flash('Admin access required.', 'danger')
            return redirect(url_for('dashboard'))
        
        return f(*args, **kwargs)
    return decorated_function

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
@login_required
def dashboard():
    conn = get_db_connection()
    user_items = conn.execute('''
        SELECT * FROM items 
        WHERE user_id = ? 
        ORDER BY created_at DESC 
        LIMIT 5
    ''', (session['user_id'],)).fetchall()
    
    lost_items = conn.execute('''
        SELECT items.*, users.username 
        FROM items 
        JOIN users ON items.user_id = users.id 
        WHERE item_type = 'lost'
        ORDER BY created_at DESC 
        LIMIT 6
    ''').fetchall()
    
    found_items = conn.execute('''
        SELECT items.*, users.username 
        FROM items 
        JOIN users ON items.user_id = users.id 
        WHERE item_type = 'found'
        ORDER BY created_at DESC 
        LIMIT 6
    ''').fetchall()
    
    total_items = conn.execute('SELECT COUNT(*) as count FROM items').fetchone()['count']
    lost_count = conn.execute('SELECT COUNT(*) as count FROM items WHERE item_type = "lost"').fetchone()['count']
    found_count = conn.execute('SELECT COUNT(*) as count FROM items WHERE item_type = "found"').fetchone()['count']
    resolved_count = conn.execute('SELECT COUNT(*) as count FROM items WHERE status = "resolved"').fetchone()['count']
    
    notifications = get_user_notifications(session['user_id'], limit=5, unread_only=True)
    unread_count = get_unread_count(session['user_id'])
    
    matches = conn.execute('''
        SELECT * FROM matches 
        WHERE lost_item_id IN (SELECT id FROM items WHERE user_id = ?)
        OR found_item_id IN (SELECT id FROM items WHERE user_id = ?)
        ORDER BY created_at DESC LIMIT 5
    ''', (session['user_id'], session['user_id'])).fetchall()
    
    conn.close()
    
    return render_template('dashboard.html', 
                         user_items=user_items,
                         lost_items=lost_items, 
                         found_items=found_items,
                         total_items=total_items,
                         lost_count=lost_count,
                         found_count=found_count,
                         resolved_count=resolved_count,
                         notifications=notifications,
                         unread_count=unread_count,
                         matches=matches,
                         username=session.get('username'))

@app.route('/notifications')
@login_required
def notifications_page():
    all_notifications = get_user_notifications(session['user_id'], limit=50)
    unread_count = get_unread_count(session['user_id'])
    return render_template('notifications.html', 
                         notifications=all_notifications,
                         unread_count=unread_count)

@app.route('/notifications/read/<int:notification_id>')
@login_required
def mark_notification_as_read(notification_id):
    if mark_notification_read(notification_id, session['user_id']):
        flash('Notification marked as read.', 'success')
    else:
        flash('Could not mark notification as read.', 'danger')
    return redirect(request.referrer or url_for('notifications_page'))

@app.route('/notifications/read-all')
@login_required
def mark_all_as_read():
    if mark_all_notifications_read(session['user_id']):
        flash('All notifications marked as read.', 'success')
    else:
        flash('Could not mark notifications as read.', 'danger')
    return redirect(url_for('notifications_page'))

@app.route('/notifications/delete/<int:notification_id>')
@login_required
def delete_notification_route(notification_id):
    if delete_notification(notification_id, session['user_id']):
        flash('Notification deleted.', 'success')
    else:
        flash('Could not delete notification.', 'danger')
    return redirect(url_for('notifications_page'))

@app.route('/notifications/clear-all')
@login_required
def clear_all_notifications():
    conn = get_db_connection()
    try:
        conn.execute('DELETE FROM notifications WHERE user_id = ?', (session['user_id'],))
        conn.commit()
        flash('All notifications cleared.', 'success')
    except Exception as e:
        print(f"Error clearing notifications: {e}")
        flash('Could not clear notifications.', 'danger')
    finally:
        conn.close()
    return redirect(url_for('notifications_page'))

@app.route('/api/notifications/count')
@login_required
def get_notification_count():
    count = get_unread_count(session['user_id'])
    return jsonify({'count': count})

@app.route('/api/notifications/recent')
@login_required
def get_recent_notifications():
    notifications = get_user_notifications(session['user_id'], limit=10, unread_only=True)
    result = []
    for notif in notifications:
        result.append({
            'id': notif['id'],
            'title': notif['title'],
            'message': notif['message'],
            'type': notif['type'],
            'time_ago': get_time_ago(notif['created_at'])
        })
    
    return jsonify({'notifications': result})

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        
        if password != confirm_password:
            flash('Passwords do not match.', 'danger')
            return redirect(url_for('register'))
        
        if len(password) < 6:
            flash('Password must be at least 6 characters.', 'danger')
            return redirect(url_for('register'))
        
        hashed_password = generate_password_hash(password)
        
        conn = get_db_connection()
        try:
            conn.execute('INSERT INTO users (username, email, password, role) VALUES (?, ?, ?, ?)',
                        (username, email, hashed_password, 'user'))
            conn.commit()
            
            # Send welcome email
            welcome_html = f"""
            <h2>Welcome to Campus Recovery Network!</h2>
            <p>Hi {username},</p>
            <p>Thank you for registering with Campus Recovery Network. You can now:</p>
            <ul>
                <li>Report lost or found items</li>
                <li>Search for items</li>
                <li>Claim items that belong to you</li>
                <li>Get AI-powered match notifications</li>
            </ul>
            <p>Get started by visiting your <a href="http://localhost:5001/dashboard">dashboard</a>.</p>
            """
            send_email_notification(email, 'Welcome to Campus Recovery Network!', welcome_html)
            
            flash('Registration successful! Please log in.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username or email already exists.', 'danger')
            return redirect(url_for('register'))
        finally:
            conn.close()
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        identifier = request.form.get('identifier')
        password = request.form.get('password')
        
        if not identifier or not password:
            flash('Please provide both username and password.', 'danger')
            return redirect(url_for('login'))
        
        conn = get_db_connection()
        
        user = conn.execute('''
            SELECT * FROM users 
            WHERE username = ? OR email = ?
        ''', (identifier, identifier)).fetchone()
        
        conn.close()
        
        if user:
            if check_password_hash(user['password'], password):
                session['user_id'] = user['id']
                session['username'] = user['username']
                session['role'] = user['role']
                session['is_premium'] = user['is_premium']
                flash(f'Welcome back, {user["username"]}!', 'success')
                return redirect(url_for('dashboard'))
            else:
                flash('Invalid username or password.', 'danger')
        else:
            flash('Invalid username or password.', 'danger')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/report', methods=['GET', 'POST'])
@login_required
def report():
    if request.method == 'POST':
        item_type = request.form['item_type']
        title = request.form['title']
        description = request.form['description']
        location = request.form['location']
        date_lost_found = request.form['date_lost_found']
        item_category = request.form.get('item_category', 'other')
        color = request.form.get('color', '')
        brand = request.form.get('brand', '')
        
        image_filename = None
        if 'image' in request.files:
            file = request.files['image']
            if file and allowed_file(file.filename):
                image_filename = save_file(file)
        
        conn = get_db_connection()
        
        try:
            cursor = conn.execute('''
                INSERT INTO items (user_id, item_type, title, description, location, 
                                  date_lost_found, image_path, item_category, color, brand)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (session['user_id'], item_type, title, description, location, 
                  date_lost_found, image_filename, item_category, color, brand))
            
            item_id = cursor.lastrowid
            
            system_metrics.track_report()
            
            # Process with AI if image uploaded
            if image_filename and (img_model or yolo_model or clip_model):
                try:
                    img_path = os.path.join(app.config['UPLOAD_FOLDER'], image_filename)
                    
                    suggestions = analyze_image_for_autofill(img_path)
                    
                    if suggestions:
                        conn.execute('''
                            UPDATE items 
                            SET ai_item_name = ?, 
                                ai_brand_model = ?,
                                ai_dominant_color = ?,
                                ai_confidence_scores = ?
                            WHERE id = ?
                        ''', (
                            suggestions.get('item_name'),
                            suggestions.get('brand'),
                            suggestions.get('color'),
                            json.dumps(suggestions.get('confidence_scores', {})),
                            item_id
                        ))
                        
                        print(f"AI suggestions stored for item {item_id}: {suggestions}")
                    
                    img_features = extract_image_features(img_path)
                    
                    if img_features:
                        conn.execute('''
                            UPDATE items 
                            SET image_embedding = ?, 
                                ai_category = ?,
                                ai_colors = ?,
                                mobilenet_embedding = ?,
                                efficientnet_embedding = ?,
                                vit_embedding = ?
                            WHERE id = ?
                        ''', (
                            json.dumps(img_features.get('mobilenet_embedding', [])), 
                            img_features.get('category', 'unknown'),
                            json.dumps(img_features.get('colors', [])),
                            json.dumps(img_features.get('mobilenet_embedding', [])),
                            json.dumps(img_features.get('efficientnet_embedding', [])),
                            json.dumps(img_features.get('vit_embedding', [])),
                            item_id
                        ))
                except Exception as e:
                    print(f"AI processing error: {e}")
            
            # Get user email for notification (BEFORE closing the connection)
            user = conn.execute('SELECT email FROM users WHERE id = ?', (session['user_id'],)).fetchone()
            
            # Commit all changes
            conn.commit()
            
            # Create in-app notification
            create_notification(
                session['user_id'],
                'Report Submitted',
                f'Your {item_type} item "{title}" has been reported successfully!',
                'success',
                f'/item/{item_id}',
                {'item_id': item_id, 'item_type': item_type}
            )
            
            # Send email notification (after commit but before closing)
            if user and user['email']:
                email_html = create_notification_email_template('report_submitted', {
                    'item_type': item_type,
                    'item_title': title
                })
                send_email_notification(user['email'], f'Report Submitted: {title}', email_html)
            
            # Start automated matching in a background thread
            if item_type == 'lost':
                threading.Thread(target=find_matches_for_item, args=(item_id,)).start()
            
            flash(f'Item reported successfully!', 'success')
            return redirect(url_for('view_item', item_id=item_id))
        except Exception as e:
            conn.rollback()
            print(f"Error in report submission: {e}")
            flash('An error occurred while submitting your report. Please try again.', 'danger')
            return redirect(url_for('report'))
        finally:
            conn.close()
    
    return render_template('report.html')

def find_matches_for_item(item_id):
    with app.app_context():
        conn = get_db_connection()
        item = conn.execute('SELECT * FROM items WHERE id = ?', (item_id,)).fetchone()
        if not item:
            conn.close()
            return
        
        opposite_type = 'found' if item['item_type'] == 'lost' else 'lost'
        
        candidates = conn.execute('''
            SELECT * FROM items 
            WHERE item_type = ? 
            AND id != ?
            AND user_id != ?
            AND status = 'active'
        ''', (opposite_type, item_id, item['user_id'])).fetchall()
        
        matches_found = 0
        
        for candidate in candidates:
            score = calculate_match_score(item, candidate)
            if score > 0.5:
                if item['item_type'] == 'lost':
                    lost_id, found_id = item_id, candidate['id']
                else:
                    lost_id, found_id = candidate['id'], item_id
                
                conn.execute('''
                    INSERT INTO matches (lost_item_id, found_item_id, match_score, status)
                    VALUES (?, ?, ?, ?)
                ''', (lost_id, found_id, score, 'pending'))
                
                matches_found += 1
                
                create_notification(
                    item['user_id'],
                    'Potential Match Found!',
                    f'We found a potential match for your item "{item["title"]}"',
                    'match',
                    f'/item/{item_id}',
                    {'match_score': score}
                )
                
                system_metrics.track_match(lost_id, found_id, score)
        
        if matches_found > 0:
            print(f"✓ Found {matches_found} matches for item {item_id}")
        
        conn.commit()
        conn.close()

@app.route('/api/analyze-image', methods=['POST'])
@login_required
def analyze_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    file = request.files['image']
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400
    
    try:
        temp_filename = f"temp_{uuid.uuid4().hex}.jpg"
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], temp_filename)
        file.save(temp_path)
        
        suggestions = analyze_image_for_autofill(temp_path)
        
        try:
            os.remove(temp_path)
        except:
            pass
        
        if suggestions:
            return jsonify({
                'success': True,
                'suggestions': suggestions
            })
        else:
            return jsonify({
                'success': False,
                'message': 'Could not analyze image'
            })
    except Exception as e:
        print(f"Image analysis error: {e}")
        return jsonify({'error': 'Analysis failed'}), 500

@app.route('/api/generate-description', methods=['POST'])
@login_required
def generate_description():
    """Generate a detailed item description from form inputs"""
    data = request.get_json()
    
    title = data.get('title', '')
    color = data.get('color', '')
    brand = data.get('brand', '')
    location = data.get('location', '')
    date = data.get('date', '')
    item_type = data.get('item_type', 'lost')
    
    if not title:
        return jsonify({'success': False, 'error': 'Title is required'}), 400
    
    # Format date if provided
    date_str = ''
    if date:
        try:
            date_obj = datetime.strptime(date, '%Y-%m-%d')
            date_str = date_obj.strftime('%B %d, %Y')
        except:
            date_str = date
    
    # Generate description based on item type and inputs
    action = "lost" if item_type == "lost" else "found"
    
    # Build description parts
    description_parts = []
    
    # Start with basic info
    if brand and color:
        description_parts.append(f"This {color} {brand} {title}")
    elif brand:
        description_parts.append(f"This {brand} {title}")
    elif color:
        description_parts.append(f"This {color} {title}")
    else:
        description_parts.append(f"This {title}")
    
    # Add action and location
    if location and date_str:
        description_parts.append(f"was {action} at {location} on {date_str}.")
    elif location:
        description_parts.append(f"was {action} at {location}.")
    elif date_str:
        description_parts.append(f"was {action} on {date_str}.")
    else:
        description_parts.append(f"was {action}.")
    
    # Add descriptive details based on item type
    if "phone" in title.lower() or "smartphone" in title.lower() or "iphone" in title.lower():
        description_parts.append(" It has a touchscreen display and typical smartphone features.")
        if "case" in title.lower() or "cover" in title.lower():
            description_parts.append(" The phone case may have protective features or a unique design.")
    elif "laptop" in title.lower() or "notebook" in title.lower() or "macbook" in title.lower():
        description_parts.append(" This portable computer has a keyboard, trackpad, and display screen.")
    elif "wallet" in title.lower():
        description_parts.append(" It contains slots for cards and a compartment for cash.")
        if color:
            description_parts.append(f" The {color} leather/fabric material shows normal wear.")
    elif "backpack" in title.lower() or "bag" in title.lower():
        description_parts.append(" This bag has multiple compartments for storage and adjustable straps.")
    elif "book" in title.lower() or "textbook" in title.lower():
        description_parts.append(" The book contains academic content and may have notes or highlights.")
    elif "key" in title.lower():
        description_parts.append(" There may be multiple keys on a keyring, possibly with a keychain or fob.")
    elif "headphone" in title.lower() or "earbud" in title.lower():
        description_parts.append(" These audio devices may be wireless or wired with a charging case.")
    elif "watch" in title.lower():
        description_parts.append(" This timepiece has a watch face and band, possibly with smart features.")
    elif "glasses" in title.lower() or "sunglasses" in title.lower():
        description_parts.append(" These eyewear items have lenses and frames, possibly with a protective case.")
    elif "id" in title.lower() or "card" in title.lower():
        description_parts.append(" This identification card contains personal information and a photo.")
    
    # Add condition note
    description_parts.append(" The item is in average used condition with normal wear from use.")
    
    # Add request for additional info
    description_parts.append(" Please contact if you have any information about this item.")
    
    # Combine all parts
    full_description = " ".join(description_parts)
    
    return jsonify({
        'success': True,
        'description': full_description
    })

@app.route('/item/<int:item_id>')
def view_item(item_id):
    conn = get_db_connection()
    item = conn.execute('''
        SELECT items.*, users.username, users.email
        FROM items
        JOIN users ON items.user_id = users.id
        WHERE items.id = ?
    ''', (item_id,)).fetchone()
    if not item:
        flash('Item not found.', 'danger')
        return redirect(url_for('dashboard'))
    
    if item['item_type'] == 'lost':
        similar_items = conn.execute('''
            SELECT * FROM items 
            WHERE item_type = 'found' 
            AND item_category = ?
            AND id != ?
            AND status = 'active'
            ORDER BY created_at DESC 
            LIMIT 5
        ''', (item['item_category'], item_id)).fetchall()
    else:
        similar_items = conn.execute('''
            SELECT * FROM items 
            WHERE item_type = 'lost' 
            AND item_category = ?
            AND id != ?
            AND status = 'active'
            ORDER BY created_at DESC 
            LIMIT 5
        ''', (item['item_category'], item_id)).fetchall()
    
    if item['item_type'] == 'lost':
        matches = conn.execute('''
            SELECT m.*, i.*, i.id as item_id
            FROM matches m
            JOIN items i ON m.found_item_id = i.id
            WHERE m.lost_item_id = ?
            ORDER BY m.match_score DESC
        ''', (item_id,)).fetchall()
    else:
        matches = conn.execute('''
            SELECT m.*, i.*, i.id as item_id
            FROM matches m
            JOIN items i ON m.lost_item_id = i.id
            WHERE m.found_item_id = ?
            ORDER BY m.match_score DESC
        ''', (item_id,)).fetchall()
    
    conn.close()
    
    return render_template('view_item.html', item=item, similar_items=similar_items, matches=matches)

@app.route('/search')
def search():
    query = request.args.get('q', '')
    category = request.args.get('category', '')
    location = request.args.get('location', '')
    item_type = request.args.get('type', '')
    conn = get_db_connection()
    
    sql = '''
        SELECT items.*, users.username 
        FROM items 
        JOIN users ON items.user_id = users.id 
        WHERE status = 'active'
    '''
    params = []
    
    if query:
        sql += " AND (title LIKE ? OR description LIKE ? OR brand LIKE ? OR ai_item_name LIKE ?)"
        search_term = f"%{query}%"
        params.extend([search_term, search_term, search_term, search_term])
    
    if category:
        sql += " AND item_category = ?"
        params.append(category)
    
    if location:
        sql += " AND location LIKE ?"
        params.append(f"%{location}%")
    
    if item_type:
        sql += " AND item_type = ?"
        params.append(item_type)
    
    sql += " ORDER BY created_at DESC"
    
    items = conn.execute(sql, params).fetchall()
    conn.close()
    
    system_metrics.track_search(query, len(items), False)
    
    return render_template('search.html', items=items, query=query)

@app.route('/api/semantic-search', methods=['POST'])
def semantic_search():
    """AI-powered semantic search endpoint"""
    data = request.get_json()
    query = data.get('query', '')
    if not query:
        return jsonify({'error': 'No query provided'}), 400
    
    conn = get_db_connection()
    
    # Get all active items
    items = conn.execute('''
        SELECT * FROM items 
        WHERE status = 'active'
        ORDER BY created_at DESC
    ''').fetchall()
    
    results = []
    
    # Simple keyword matching for now (would use embeddings in production)
    query_lower = query.lower()
    keywords = query_lower.split()
    
    for item in items:
        score = 0
        text = f"{item['title']} {item['description']} {item['location']} {item['color']} {item['brand']}".lower()
        
        # Calculate simple relevance score
        for keyword in keywords:
            if keyword in text:
                score += 1
        
        # Boost score for exact matches
        if query_lower in item['title'].lower():
            score += 3
        if query_lower in item['description'].lower():
            score += 2
        
        if score > 0:
            results.append({
                'id': item['id'],
                'title': item['title'],
                'description': item['description'][:150] + '...',
                'item_type': item['item_type'],
                'location': item['location'],
                'date_lost_found': item['date_lost_found'],
                'image_path': item['image_path'],
                'username': item['username'],
                'score': min(round((score / 10) * 100, 1), 100)
            })
    
    # Sort by score
    results.sort(key=lambda x: x['score'], reverse=True)
    
    conn.close()
    
    return jsonify({'results': results[:20]})

@app.route('/api/satisfaction', methods=['POST'])
@login_required
def submit_satisfaction():
    data = request.get_json()
    rating = data.get('rating')
    feedback = data.get('feedback', '')
    if not rating or not 1 <= int(rating) <= 5:
        return jsonify({'error': 'Invalid rating'}), 400
    
    system_metrics.track_user_satisfaction(int(rating), feedback)
    return jsonify({'success': True})

@app.route('/api/match/<int:match_id>/respond', methods=['POST'])
@login_required
def respond_to_match(match_id):
    data = request.get_json()
    response = data.get('response')
    conn = get_db_connection()
    
    match = conn.execute('SELECT * FROM matches WHERE id = ?', (match_id,)).fetchone()
    if not match:
        conn.close()
        return jsonify({'error': 'Match not found'}), 404
    
    conn.execute('''
        UPDATE matches 
        SET status = ?, responded_at = CURRENT_TIMESTAMP
        WHERE id = ?
    ''', (response, match_id))
    
    if response == 'accept':
        lost_item = conn.execute('SELECT * FROM items WHERE id = ?', (match['lost_item_id'],)).fetchone()
        found_item = conn.execute('SELECT * FROM items WHERE id = ?', (match['found_item_id'],)).fetchone()
        
        # Get user emails
        lost_user = conn.execute('SELECT email FROM users WHERE id = ?', (lost_item['user_id'],)).fetchone()
        found_user = conn.execute('SELECT email FROM users WHERE id = ?', (found_item['user_id'],)).fetchone()
        
        create_notification(
            lost_item['user_id'],
            'Match Accepted!',
            f'Your match for "{lost_item["title"]}" has been accepted. Please contact the finder.',
            'success',
            f'/item/{lost_item["id"]}',
            {'match_id': match_id}
        )
        
        create_notification(
            found_item['user_id'],
            'Match Accepted!',
            f'Your found item "{found_item["title"]}" has been matched with its owner.',
            'success',
            f'/item/{found_item["id"]}',
            {'match_id': match_id}
        )
        
        # Send email notifications
        if lost_user and lost_user['email']:
            email_html = create_notification_email_template('claim_approved', {
                'item_title': lost_item['title']
            })
            send_email_notification(lost_user['email'], '✅ Match Accepted!', email_html)
        
        if found_user and found_user['email']:
            email_html = create_notification_email_template('claim_approved', {
                'item_title': found_item['title']
            })
            send_email_notification(found_user['email'], '✅ Item Matched with Owner!', email_html)
        
        system_metrics.track_match(match['lost_item_id'], match['found_item_id'], match['match_score'])
        
        if lost_item['date_lost_found'] and found_item['date_lost_found']:
            system_metrics.track_recovery_time(lost_item['date_lost_found'], found_item['date_lost_found'])
    
    conn.commit()
    conn.close()
    
    return jsonify({'success': True})

@app.route('/chat', methods=['POST'])
@login_required
def chat():
    data = request.get_json()
    user_input = data.get('message', '')
    if not user_input:
        return jsonify({'response': 'Please provide a message.'})
    
    conn = get_db_connection()
    user = conn.execute('SELECT username FROM users WHERE id = ?', 
                       (session['user_id'],)).fetchone()
    conn.close()
    
    username = user['username'] if user else session.get('username', 'there')
    
    response = chatbot_response(user_input, session['user_id'], username)
    
    conn = get_db_connection()
    conn.execute('''
        INSERT INTO chat_history (user_id, message, response, is_ai)
        VALUES (?, ?, ?, ?)
    ''', (session['user_id'], user_input, response, 1))
    conn.commit()
    conn.close()
    
    return jsonify({'response': response})

@app.route('/chat/image-upload', methods=['POST'])
@login_required
def chat_image_upload():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    file = request.files['image']
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400
    
    try:
        filename = save_file(file)
        if not filename:
            return jsonify({'error': 'Failed to save image'}), 400
        
        current_report = conversation_memory.get_current_report(session['user_id'])
        if current_report:
            conversation_memory.update_report(session['user_id'], 'image_filename', filename)
            
            img_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            if yolo_model or clip_model:
                try:
                    suggestions = analyze_image_for_autofill(img_path)
                    if suggestions:
                        if suggestions.get('item_name'):
                            conversation_memory.update_report(session['user_id'], 'ai_item_name', suggestions['item_name'])
                        if suggestions.get('color'):
                            conversation_memory.update_report(session['user_id'], 'ai_color', suggestions['color'])
                        if suggestions.get('brand'):
                            conversation_memory.update_report(session['user_id'], 'ai_brand', suggestions['brand'])
                except Exception as e:
                    print(f"AI image processing error: {e}")
        
        return jsonify({
            'success': True,
            'filename': filename,
            'url': f"/static/uploads/{filename}"
        })
    except Exception as e:
        print(f"Chat image upload error: {e}")
        return jsonify({'error': 'Upload failed'}), 500

@app.route('/chat/report/status', methods=['GET'])
@login_required
def get_chat_report_status():
    current_report = conversation_memory.get_current_report(session['user_id'])
    if current_report:
        return jsonify({
            'in_progress': True,
            'step': current_report['step'],
            'item_type': current_report['item_type'],
            'data': current_report['data']
        })
    return jsonify({'in_progress': False})

@app.route('/chat/report/cancel', methods=['POST'])
@login_required
def cancel_chat_report():
    conversation_memory.complete_report(session['user_id'])
    return jsonify({'success': True, 'message': 'Report cancelled.'})

@app.route('/find_matches/<int:item_id>')
@login_required
def find_matches(item_id):
    matches = []
    conn = get_db_connection()
    item = conn.execute('SELECT * FROM items WHERE id = ?', (item_id,)).fetchone()
    
    if not item:
        return jsonify({'error': 'Item not found'}), 404
    
    opposite_type = 'found' if item['item_type'] == 'lost' else 'lost'
    
    candidates = conn.execute('''
        SELECT * FROM items 
        WHERE item_type = ? 
        AND id != ?
        AND user_id != ?
        AND status = 'active'
    ''', (opposite_type, item_id, session['user_id'])).fetchall()
    
    for candidate in candidates:
        score = calculate_match_score(item, candidate)
        if score > 0.3:
            matches.append({
                'item_id': candidate['id'],
                'title': candidate['title'],
                'description': candidate['description'][:100] + '...',
                'image_path': candidate['image_path'],
                'score': round(score * 100, 1),
                'location': candidate['location']
            })
    
    matches.sort(key=lambda x: x['score'], reverse=True)
    
    conn.close()
    return jsonify({'matches': matches[:10]})

def calculate_match_score(item1, item2):
    score = 0.0
    if item1['item_category'] == item2['item_category']:
        score += 0.3
    
    if item1['location'] and item2['location']:
        loc1 = item1['location'].lower()
        loc2 = item2['location'].lower()
        if loc1 in loc2 or loc2 in loc1:
            score += 0.2
    
    try:
        date1 = datetime.strptime(item1['date_lost_found'], '%Y-%m-%d')
        date2 = datetime.strptime(item2['date_lost_found'], '%Y-%m-%d')
        days_diff = abs((date2 - date1).days)
        if days_diff <= 7:
            score += 0.2 * (1 - days_diff/7)
    except:
        pass
    
    if item1['color'] and item2['color']:
        colors1 = set(item1['color'].lower().split())
        colors2 = set(item2['color'].lower().split())
        if colors1.intersection(colors2):
            score += 0.15
    
    if item1['brand'] and item2['brand'] and item1['brand'].lower() == item2['brand'].lower():
        score += 0.15
    
    if item1['image_embedding'] and item2['image_embedding']:
        try:
            emb1 = np.array(json.loads(item1['image_embedding']))
            emb2 = np.array(json.loads(item2['image_embedding']))
            if len(emb1) == len(emb2):
                sim = cosine_similarity([emb1], [emb2])[0][0]
                score += sim * 0.2
        except:
            pass
    
    return min(score, 1.0)

@app.route('/claim', methods=['POST'])
@login_required
def claim_item():
    item_id = request.form['item_id']
    proof_text = request.form.get('proof_text', '')
    proof_image = None
    if 'proof_image' in request.files:
        file = request.files['proof_image']
        if file and allowed_file(file.filename):
            proof_image = save_file(file)
    
    conn = get_db_connection()
    
    existing = conn.execute('SELECT * FROM claims WHERE item_id = ? AND status = "pending"', 
                           (item_id,)).fetchone()
    if existing:
        flash('This item already has a pending claim.', 'warning')
        return redirect(url_for('view_item', item_id=item_id))
    
    item = conn.execute('SELECT user_id, title FROM items WHERE id = ?', (item_id,)).fetchone()
    
    conn.execute('''
        INSERT INTO claims (item_id, claimant_id, proof_text, proof_image, status)
        VALUES (?, ?, ?, ?, ?)
    ''', (item_id, session['user_id'], proof_text, proof_image, 'pending'))
    
    system_metrics.track_claim(False)
    
    # Get claimant info
    claimant = conn.execute('SELECT username, email FROM users WHERE id = ?', (session['user_id'],)).fetchone()
    
    # Get owner info
    owner = conn.execute('SELECT email FROM users WHERE id = ?', (item['user_id'],)).fetchone()
    
    create_notification(
        item['user_id'],
        'New Claim Received',
        f'{claimant["username"]} has claimed your item: {item["title"]}. Please review the claim.',
        'warning',
        f'/item/{item_id}',
        {'claimant_id': session['user_id'], 'item_id': item_id}
    )
    
    # Send email to owner
    if owner and owner['email']:
        email_html = create_notification_email_template('claim_received', {
            'item_title': item['title']
        })
        send_email_notification(owner['email'], f'📝 New Claim for Your Item: {item["title"]}', email_html)
    
    conn.commit()
    conn.close()
    
    flash('Claim submitted successfully! The owner will review it.', 'success')
    return redirect(url_for('view_item', item_id=item_id))

@app.route('/admin/dashboard')
@admin_required
def admin_dashboard():
    conn = get_db_connection()
    # Statistics
    stats = {
        'total_users': conn.execute('SELECT COUNT(*) FROM users').fetchone()[0],
        'total_items': conn.execute('SELECT COUNT(*) FROM items').fetchone()[0],
        'pending_claims': conn.execute('SELECT COUNT(*) FROM claims WHERE status = "pending"').fetchone()[0],
        'resolved_items': conn.execute('SELECT COUNT(*) FROM items WHERE status = "resolved"').fetchone()[0],
        'total_matches': conn.execute('SELECT COUNT(*) FROM matches').fetchone()[0],
        'successful_matches': conn.execute('SELECT COUNT(*) FROM matches WHERE status = "accepted"').fetchone()[0]
    }
    
    # Get all non-admin users
    users = conn.execute('''
        SELECT u.*, 
               (SELECT COUNT(*) FROM items WHERE user_id = u.id) as item_count
        FROM users u 
        WHERE u.role != 'admin'
        ORDER BY u.created_at DESC
    ''').fetchall()
    
    # Recent claims with all details
    claims = conn.execute('''
        SELECT claims.*, items.title, items.description as item_description, 
               users.username as claimant_name, users.email as claimant_email,
               owner.username as owner_name, owner.email as owner_email
        FROM claims
        JOIN items ON claims.item_id = items.id
        JOIN users ON claims.claimant_id = users.id
        JOIN users as owner ON items.user_id = owner.id
        ORDER BY claims.created_at DESC
        LIMIT 20
    ''').fetchall()
    
    # Hotspot analysis
    hotspots = conn.execute('''
        SELECT location, COUNT(*) as count, item_type
        FROM items
        WHERE location IS NOT NULL AND location != ''
        GROUP BY location, item_type
        ORDER BY count DESC
        LIMIT 10
    ''').fetchall()
    
    # Recent matches
    matches = conn.execute('''
        SELECT m.*, 
                l.title as lost_title, f.title as found_title,
               u1.username as lost_owner, u2.username as found_owner
        FROM matches m
        JOIN items l ON m.lost_item_id = l.id
        JOIN items f ON m.found_item_id = f.id
        JOIN users u1 ON l.user_id = u1.id
        JOIN users u2 ON f.user_id = u2.id
        ORDER BY m.created_at DESC
        LIMIT 20
    ''').fetchall()
    
    conn.close()
    
    # Get system metrics
    recovery_rate = system_metrics.get_recovery_rate()
    avg_recovery_time = system_metrics.get_average_recovery_time()
    satisfaction_score = system_metrics.get_user_satisfaction_score()
    daily_stats = system_metrics.get_daily_stats(30)
    
    # Model accuracies
    model_accuracies = {
        'yolo': system_metrics.get_model_accuracy('yolo'),
        'clip': system_metrics.get_model_accuracy('clip'),
        'mobilenet': system_metrics.get_model_accuracy('mobilenet'),
        'efficientnet': system_metrics.get_model_accuracy('efficientnet'),
        'vit': system_metrics.get_model_accuracy('vit')
    }
    
    return render_template('admin_dashboard.html', 
                         stats=stats, 
                         users=users,
                         claims=claims, 
                         hotspots=hotspots,
                         matches=matches,
                         recovery_rate=recovery_rate,
                         avg_recovery_time=avg_recovery_time,
                         satisfaction_score=satisfaction_score,
                         daily_stats=daily_stats,
                         model_accuracies=model_accuracies,
                         page=request.args.get('page', 1, type=int),
                         has_prev=False,
                         has_next=False,
                         total_pages=1,
                         datetime=datetime)

@app.route('/admin/user/<int:user_id>/details')
@admin_required
def admin_user_details(user_id):
    conn = get_db_connection()
    user = conn.execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
    if not user:
        conn.close()
        return jsonify({'error': 'User not found'}), 404
    
    # Get user stats
    stats = {
        'total_items': conn.execute('SELECT COUNT(*) FROM items WHERE user_id = ?', (user_id,)).fetchone()[0],
        'active_claims': conn.execute('SELECT COUNT(*) FROM claims WHERE claimant_id = ? AND status = "pending"', (user_id,)).fetchone()[0],
        'lost_items': conn.execute('SELECT COUNT(*) FROM items WHERE user_id = ? AND item_type = "lost"', (user_id,)).fetchone()[0],
        'found_items': conn.execute('SELECT COUNT(*) FROM items WHERE user_id = ? AND item_type = "found"', (user_id,)).fetchone()[0],
        'resolved_items': conn.execute('SELECT COUNT(*) FROM items WHERE user_id = ? AND status = "resolved"', (user_id,)).fetchone()[0]
    }
    
    # Get recent items
    recent_items = conn.execute('''
        SELECT * FROM items 
        WHERE user_id = ?
        ORDER BY created_at DESC LIMIT 5
    ''', (user_id,)).fetchall()
    
    # Get recent activity
    recent_activity = conn.execute('''
        (SELECT 'notification' as type, title, message, created_at
        FROM notifications 
        WHERE user_id = ?
        ORDER BY created_at DESC LIMIT 5)
        UNION
        (SELECT 'item' as type, title, description as message, created_at
        FROM items 
        WHERE user_id = ?
        ORDER BY created_at DESC LIMIT 5)
        ORDER BY created_at DESC LIMIT 10
    ''', (user_id, user_id)).fetchall()
    
    conn.close()
    
    return jsonify({
        'user': dict(user),
        'stats': stats,
        'recent_items': [dict(item) for item in recent_items],
        'recent_activity': [dict(activity) for activity in recent_activity]
    })

@app.route('/admin/user/<int:user_id>/ban', methods=['POST'])
@admin_required
def admin_ban_user(user_id):
    conn = get_db_connection()
    user = conn.execute('SELECT username, role, email FROM users WHERE id = ?', (user_id,)).fetchone()
    if not user:
        conn.close()
        return jsonify({'success': False, 'message': 'User not found'}), 404
    
    if user['role'] == 'admin':
        conn.close()
        return jsonify({'success': False, 'message': 'Cannot ban admin users'}), 400
    
    conn.execute('UPDATE users SET is_banned = 1, ban_reason = "Banned by admin" WHERE id = ?', (user_id,))
    
    conn.execute('''
        INSERT INTO admin_actions (admin_id, action_type, target_user_id, details)
        VALUES (?, ?, ?, ?)
    ''', (session['user_id'], 'ban_user', user_id, f'Banned user: {user["username"]}'))
    
    conn.commit()
    conn.close()
    
    return jsonify({'success': True, 'message': f'User {user["username"]} has been banned'})

@app.route('/admin/user/<int:user_id>/unban', methods=['POST'])
@admin_required
def admin_unban_user(user_id):
    conn = get_db_connection()
    user = conn.execute('SELECT username FROM users WHERE id = ?', (user_id,)).fetchone()
    if not user:
        conn.close()
        return jsonify({'success': False, 'message': 'User not found'}), 404
    
    conn.execute('UPDATE users SET is_banned = 0, ban_reason = NULL WHERE id = ?', (user_id,))
    
    conn.execute('''
        INSERT INTO admin_actions (admin_id, action_type, target_user_id, details)
        VALUES (?, ?, ?, ?)
    ''', (session['user_id'], 'unban_user', user_id, f'Unbanned user: {user["username"]}'))
    
    conn.commit()
    conn.close()
    
    return jsonify({'success': True, 'message': f'User {user["username"]} has been unbanned'})

@app.route('/admin/user/<int:user_id>/delete', methods=['POST'])
@admin_required
def admin_delete_user(user_id):
    conn = get_db_connection()
    user = conn.execute('SELECT username, role FROM users WHERE id = ?', (user_id,)).fetchone()
    if not user:
        conn.close()
        return jsonify({'success': False, 'message': 'User not found'}), 404
    
    if user['role'] == 'admin':
        conn.close()
        return jsonify({'success': False, 'message': 'Cannot delete admin users'}), 400
    
    conn.execute('DELETE FROM users WHERE id = ?', (user_id,))
    
    conn.execute('''
        INSERT INTO admin_actions (admin_id, action_type, target_user_id, details)
        VALUES (?, ?, ?, ?)
    ''', (session['user_id'], 'delete_user', user_id, f'Deleted user: {user["username"]}'))
    
    conn.commit()
    conn.close()
    
    return jsonify({'success': True, 'message': f'User {user["username"]} has been deleted'})

@app.route('/admin/user/create', methods=['POST'])
@admin_required
def admin_create_user():
    data = request.get_json()
    username = data.get('username')
    email = data.get('email')
    password = data.get('password')
    role = data.get('role', 'user')
    is_premium = data.get('is_premium', False)
    
    if not username or not email or not password:
        return jsonify({'success': False, 'message': 'Missing required fields'}), 400
    
    if len(password) < 6:
        return jsonify({'success': False, 'message': 'Password must be at least 6 characters'}), 400
    
    hashed_password = generate_password_hash(password)
    
    conn = get_db_connection()
    try:
        conn.execute('''
            INSERT INTO users (username, email, password, role, is_premium)
            VALUES (?, ?, ?, ?, ?)
        ''', (username, email, hashed_password, role, 1 if is_premium else 0))
        conn.commit()
        
        conn.execute('''
            INSERT INTO admin_actions (admin_id, action_type, details)
            VALUES (?, ?, ?)
        ''', (session['user_id'], 'create_user', f'Created user: {username}'))
        conn.commit()
        
        return jsonify({'success': True, 'message': f'User {username} created successfully'})
    except sqlite3.IntegrityError:
        return jsonify({'success': False, 'message': 'Username or email already exists'}), 400
    finally:
        conn.close()

@app.route('/admin/claim/<int:claim_id>/<action>')
@admin_required
def admin_claim_action(claim_id, action):
    conn = get_db_connection()
    claim = conn.execute('SELECT * FROM claims WHERE id = ?', (claim_id,)).fetchone()
    if not claim:
        flash('Claim not found.', 'danger')
        return redirect(url_for('admin_dashboard'))
    
    item = conn.execute('SELECT * FROM items WHERE id = ?', (claim['item_id'],)).fetchone()
    claimant = conn.execute('SELECT * FROM users WHERE id = ?', (claim['claimant_id'],)).fetchone()
    owner = conn.execute('SELECT * FROM users WHERE id = ?', (item['user_id'],)).fetchone()
    
    if action == 'approve':
        conn.execute('UPDATE claims SET status = "approved", reviewed_at = CURRENT_TIMESTAMP, reviewed_by = ? WHERE id = ?', 
                    (session['user_id'], claim_id))
        
        conn.execute('UPDATE items SET status = "resolved" WHERE id = ?', (claim['item_id'],))
        
        system_metrics.track_claim(True)
        
        create_notification(
            claim['claimant_id'],
            'Claim Approved',
            f'Your claim for "{item["title"]}" has been approved! The item has been marked as resolved.',
            'success',
            f'/item/{claim["item_id"]}',
            {'item_id': claim['item_id'], 'admin_action': 'approved'}
        )
        
        create_notification(
            item['user_id'],
            'Item Resolved',
            f'Your item "{item["title"]}" claim has been approved and marked as resolved.',
            'info',
            f'/item/{claim["item_id"]}',
            {'item_id': claim['item_id'], 'status': 'resolved'}
        )
        
        # Send email notifications
        if claimant and claimant['email']:
            email_html = create_notification_email_template('claim_approved', {
                'item_title': item['title']
            })
            send_email_notification(claimant['email'], f'✅ Claim Approved: {item["title"]}', email_html)
        
        if owner and owner['email']:
            email_html = create_notification_email_template('claim_approved', {
                'item_title': item['title']
            })
            send_email_notification(owner['email'], f'✅ Item Resolved: {item["title"]}', email_html)
        
        flash('Claim approved successfully.', 'success')
    
    elif action == 'reject':
        conn.execute('UPDATE claims SET status = "rejected", reviewed_at = CURRENT_TIMESTAMP, reviewed_by = ? WHERE id = ?', 
                    (session['user_id'], claim_id))
        
        system_metrics.track_claim(False)
        
        create_notification(
            claim['claimant_id'],
            'Claim Rejected',
            'Your claim has been rejected by the admin.',
            'danger',
            f'/item/{claim["item_id"]}',
            {'item_id': claim['item_id'], 'admin_action': 'rejected'}
        )
        
        # Send email notification
        if claimant and claimant['email']:
            email_html = create_notification_email_template('claim_rejected', {
                'item_title': item['title']
            })
            send_email_notification(claimant['email'], f'❌ Claim Rejected: {item["title"]}', email_html)
        
        flash('Claim rejected.', 'info')
    
    conn.execute('''
        INSERT INTO admin_actions (admin_id, action_type, target_user_id, details)
        VALUES (?, ?, ?, ?) 
    ''', (session['user_id'], f'claim_{action}', claim['claimant_id'], f'Claim {claim_id} for item {item["title"]}'))
    
    conn.commit()
    conn.close()
    
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/claim/<int:claim_id>/details')
@admin_required
def admin_claim_details(claim_id):
    conn = get_db_connection()
    claim = conn.execute('''
        SELECT claims.*, items.title, items.description, items.image_path,
               items.location, items.date_lost_found, items.item_category,
               items.color, items.brand,
               claimant.username as claimant_name, claimant.email as claimant_email,
               owner.username as owner_name, owner.email as owner_email
        FROM claims
        JOIN items ON claims.item_id = items.id
        JOIN users as claimant ON claims.claimant_id = claimant.id
        JOIN users as owner ON items.user_id = owner.id
        WHERE claims.id = ?
    ''', (claim_id,)).fetchone()
    
    conn.close()
    
    if not claim:
        return jsonify({'error': 'Claim not found'}), 404
    
    return jsonify(dict(claim))

@app.route('/admin/generate-report/<string:report_type>')
@admin_required
def admin_generate_report(report_type):
    """Generate downloadable system reports"""
    conn = get_db_connection()
    if report_type == 'users':
        # Generate users report
        data = conn.execute('''
            SELECT username, email, role, is_premium, is_banned, 
                   created_at, last_login,
                   (SELECT COUNT(*) FROM items WHERE user_id = users.id) as item_count
            FROM users
            ORDER BY created_at DESC
        ''').fetchall()
        
        # Create CSV
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(['Username', 'Email', 'Role', 'Premium', 'Banned', 'Created', 'Last Login', 'Item Count'])
        
        for row in data:
            writer.writerow([
                row['username'], row['email'], row['role'],
                'Yes' if row['is_premium'] else 'No',
                'Yes' if row['is_banned'] else 'No',
                row['created_at'], row['last_login'] or 'Never',
                row['item_count']
            ])
        
        output.seek(0)
        
        return Response(
            output.getvalue(),
            mimetype='text/csv',
            headers={'Content-Disposition': f'attachment;filename=users_report_{datetime.now().strftime("%Y%m%d")}.csv'}
        )
    
    elif report_type == 'items':
        # Generate items report
        data = conn.execute('''
            SELECT i.*, u.username, 
                   (SELECT COUNT(*) FROM matches WHERE lost_item_id = i.id OR found_item_id = i.id) as match_count
            FROM items i
            JOIN users u ON i.user_id = u.id
            ORDER BY i.created_at DESC
        ''').fetchall()
        
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(['ID', 'Title', 'Type', 'Category', 'Location', 'Status', 'User', 'Created', 'Matches'])
        
        for row in data:
            writer.writerow([
                row['id'], row['title'], row['item_type'],
                row['item_category'], row['location'], row['status'],
                row['username'], row['created_at'], row['match_count']
            ])
        
        output.seek(0)
        
        return Response(
            output.getvalue(),
            mimetype='text/csv',
            headers={'Content-Disposition': f'attachment;filename=items_report_{datetime.now().strftime("%Y%m%d")}.csv'}
        )
    
    elif report_type == 'claims':
        # Generate claims report
        data = conn.execute('''
            SELECT c.*, i.title as item_title, u.username as claimant, 
                    owner.username as owner
            FROM claims c
            JOIN items i ON c.item_id = i.id
            JOIN users u ON c.claimant_id = u.id
            JOIN users owner ON i.user_id = owner.id
            ORDER BY c.created_at DESC
        ''').fetchall()
        
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(['ID', 'Item', 'Claimant', 'Owner', 'Status', 'Created', 'Reviewed At'])
        
        for row in data:
            writer.writerow([
                row['id'], row['item_title'], row['claimant'],
                row['owner'], row['status'], row['created_at'],
                row['reviewed_at'] or 'Pending'
            ])
        
        output.seek(0)
        
        return Response(
            output.getvalue(),
            mimetype='text/csv',
            headers={'Content-Disposition': f'attachment;filename=claims_report_{datetime.now().strftime("%Y%m%d")}.csv'}
        )
    
    elif report_type == 'system':
        # Generate comprehensive system report
        stats = {
            'total_users': conn.execute('SELECT COUNT(*) FROM users').fetchone()[0],
            'total_items': conn.execute('SELECT COUNT(*) FROM items').fetchone()[0],
            'total_claims': conn.execute('SELECT COUNT(*) FROM claims').fetchone()[0],
            'total_matches': conn.execute('SELECT COUNT(*) FROM matches').fetchone()[0],
            'successful_matches': conn.execute('SELECT COUNT(*) FROM matches WHERE status = "accepted"').fetchone()[0],
            'recovery_rate': system_metrics.get_recovery_rate(),
            'avg_recovery_time': system_metrics.get_average_recovery_time(),
            'satisfaction_score': system_metrics.get_user_satisfaction_score()
        }
        
        # Create PDF report
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter)
        elements = []
        
        styles = getSampleStyleSheet()
        title_style = styles['Title']
        heading_style = styles['Heading2']
        normal_style = styles['Normal']
        
        # Title
        elements.append(Paragraph(f"System Report - {datetime.now().strftime('%Y-%m-%d %H:%M')}", title_style))
        elements.append(Spacer(1, 0.25 * inch))
        
        # Statistics
        elements.append(Paragraph("System Statistics", heading_style))
        data = [
            ['Metric', 'Value'],
            ['Total Users', stats['total_users']],
            ['Total Items', stats['total_items']],
            ['Total Claims', stats['total_claims']],
            ['Total Matches', stats['total_matches']],
            ['Successful Matches', stats['successful_matches']],
            ['Recovery Rate', f"{stats['recovery_rate']:.1f}%"],
            ['Avg Recovery Time', f"{stats['avg_recovery_time']:.1f} hours"],
            ['User Satisfaction', f"{stats['satisfaction_score']:.1f}/5"]
        ]
        
        table = Table(data)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 14),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        elements.append(table)
        
        doc.build(elements)
        buffer.seek(0)
        
        return Response(
            buffer.getvalue(),
            mimetype='application/pdf',
            headers={'Content-Disposition': f'attachment;filename=system_report_{datetime.now().strftime("%Y%m%d")}.pdf'}
        )
    
    conn.close()
    
    return jsonify({'error': 'Invalid report type'}), 400

@app.route('/admin/metrics')
@admin_required
def admin_metrics():
    return jsonify({
        'recovery_rate': system_metrics.get_recovery_rate(),
        'avg_recovery_time': system_metrics.get_average_recovery_time(),
        'satisfaction_score': system_metrics.get_user_satisfaction_score(),
        'total_reports': system_metrics.metrics['total_reports'],
        'successful_matches': system_metrics.metrics['successful_matches'],
        'total_searches': system_metrics.metrics['total_searches'],
        'total_claims': system_metrics.metrics['total_claims'],
        'approved_claims': system_metrics.metrics['approved_claims'],
        'daily_stats': system_metrics.get_daily_stats(30)
    })

def send_notification_email(to_email, subject, body):
    try:
        print(f"📧 Email to {to_email}: {subject}\n{body}")
        return True
    except Exception as e:
        print(f"Email error: {e}")
        return False

@app.route('/upload_image', methods=['POST'])
def upload_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    file = request.files['image']
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400
    
    try:
        filename = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
        blob = firebase_bucket.blob(f"item_images/{filename}")
        blob.upload_from_string(
            file.read(),
            content_type=file.content_type
        )
        blob.make_public()
        
        return jsonify({
            'url': blob.public_url,
            'filename': filename
        })
    except Exception as e:
        print(f"Firebase upload error: {e}")
        return jsonify({'error': 'Upload failed'}), 500

@app.route('/create_payment', methods=['POST'])
@login_required
def create_payment():
    try:
        payment = paypalrestsdk.Payment({
            "intent": "sale",
            "payer": {
                "payment_method": "paypal"
            },
            "transactions": [{
                "amount": {
                    "total": "9.99",
                    "currency": "USD"
                },
                "description": "Premium Features - Lost & Found Portal"
            }],
            "redirect_urls": {
                "return_url": url_for('payment_success', _external=True),
                "cancel_url": url_for('payment_cancel', _external=True)
            }
        })
        if payment.create():
            for link in payment.links:
                if link.rel == "approval_url":
                    return jsonify({'approval_url': link.href})
        else:
            return jsonify({'error': payment.error}), 400
    except Exception as e:
        print(f"PayPal error: {e}")
        return jsonify({'error': 'Payment creation failed'}), 500

@app.route('/payment/success')
@login_required
def payment_success():
    payment_id = request.args.get('paymentId')
    payer_id = request.args.get('PayerID')
    try:
        payment = paypalrestsdk.Payment.find(payment_id)
        if payment.execute({"payer_id": payer_id}):
            conn = get_db_connection()
            conn.execute('UPDATE users SET is_premium = 1 WHERE id = ?', 
                        (session['user_id'],))
            conn.commit()
            conn.close()
            
            session['is_premium'] = 1
            
            flash('Payment successful! Premium features activated.', 'success')
        else:
            flash('Payment failed. Please try again.', 'danger')
    except Exception as e:
        print(f"Payment execution error: {e}")
        flash('Payment processing error.', 'danger')
    
    return redirect(url_for('dashboard'))

@app.route('/payment/cancel')
@login_required
def payment_cancel():
    flash('Payment cancelled.', 'info')
    return redirect(url_for('dashboard'))

@app.before_request
def cleanup_old_conversations():
    last_cleanup = getattr(app, 'last_memory_cleanup', None)
    if not last_cleanup or (datetime.now() - last_cleanup).days >= 1:
        conversation_memory.clear_old_conversations(days=7)
        app.last_memory_cleanup = datetime.now()

@app.route('/api/chat/history')
@login_required
def get_chat_history():
    limit = request.args.get('limit', 20)
    conn = get_db_connection()
    history = conn.execute('''
        SELECT message, response, created_at 
        FROM chat_history 
        WHERE user_id = ? 
        ORDER BY created_at DESC 
        LIMIT ?
    ''', (session['user_id'], limit)).fetchall()
    conn.close()
    
    result = []
    for row in history:
        result.append({
            'user_message': row['message'],
            'ai_response': row['response'],
            'time': get_time_ago(row['created_at'])
        })
    
    return jsonify({'history': result[::-1]})

@app.route('/api/chat/clear', methods=['POST'])
@login_required
def clear_chat_history():
    conn = get_db_connection()
    conn.execute('DELETE FROM chat_history WHERE user_id = ?', (session['user_id'],))
    conn.commit()
    conn.close()
    if session['user_id'] in conversation_memory.memories:
        del conversation_memory.memories[session['user_id']]
        conversation_memory.save_memories()
    
    return jsonify({'success': True})

# Error handlers
@app.errorhandler(404)
def not_found_error(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500

# Start automated match engine when app starts
with app.app_context():
    def start_services():
        """Start background services"""
        match_engine.start()
    
    if not hasattr(app, 'services_started'):
        start_services()
        app.services_started = True

if __name__ == '__main__':
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
    init_db()
    start_services()
    app.run(debug=True, port=5001)
