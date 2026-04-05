-- Database schema for Lost & Found Portal
-- Complete version with admin features and matches
-- Users table with ban support
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    email TEXT UNIQUE,
    password TEXT NOT NULL,
    role TEXT DEFAULT 'user' CHECK(role IN ('user', 'admin')),
    is_premium BOOLEAN DEFAULT 0,
    is_banned BOOLEAN DEFAULT 0,
    ban_reason TEXT,
    banned_until TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_login TIMESTAMP
);

-- Items table (lost/found items)
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    item_type TEXT NOT NULL CHECK(item_type IN ('lost', 'found')),
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    location TEXT,
    date_lost_found DATE NOT NULL,
    image_path TEXT,
    item_category TEXT DEFAULT 'other',
    color TEXT,
    brand TEXT,
    status TEXT DEFAULT 'active' CHECK(status IN ('active', 'resolved', 'claimed')),
    -- AI features
    image_embedding TEXT,  -- JSON array of image features
    text_embedding TEXT,   -- JSON array of text features
    ai_category TEXT,      -- Auto-detected category
    ai_colors TEXT,        -- JSON array of dominant colors
    
    -- AI predictions from models
    ai_item_name TEXT,     -- Item name detected by YOLO
    ai_brand_model TEXT,   -- Brand/model detected by CLIP
    ai_dominant_color TEXT,-- Dominant color detected by OpenCV
    ai_confidence_scores TEXT, -- JSON with confidence scores
    
    -- Model-specific embeddings
    mobilenet_embedding TEXT,    -- MobileNetV2 features
    efficientnet_embedding TEXT, -- EfficientNet features
    vit_embedding TEXT,          -- Vision Transformer features
    
    -- Source tracking
    source TEXT DEFAULT 'web' CHECK(source IN ('web', 'chat')),
    
    -- Timestamps
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

-- Matches table for AI-detected matches
CREATE TABLE IF NOT EXISTS matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lost_item_id INTEGER NOT NULL,
    found_item_id INTEGER NOT NULL,
    match_score REAL NOT NULL,
    status TEXT DEFAULT 'pending' CHECK(status IN ('pending', 'accepted', 'rejected')),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    responded_at TIMESTAMP,
    FOREIGN KEY (lost_item_id) REFERENCES items(id) ON DELETE CASCADE,
    FOREIGN KEY (found_item_id) REFERENCES items(id) ON DELETE CASCADE
);

-- Claims table
CREATE TABLE IF NOT EXISTS claims (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id INTEGER NOT NULL,
    claimant_id INTEGER NOT NULL,
    proof_text TEXT,
    proof_image TEXT,
    status TEXT DEFAULT 'pending' CHECK(status IN ('pending', 'approved', 'rejected')),
    admin_notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    reviewed_at TIMESTAMP,
    reviewed_by INTEGER,
    FOREIGN KEY (item_id) REFERENCES items(id) ON DELETE CASCADE,
    FOREIGN KEY (claimant_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (reviewed_by) REFERENCES users(id)
);

-- Enhanced Chat history
CREATE TABLE IF NOT EXISTS chat_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    message TEXT NOT NULL,
    response TEXT NOT NULL,
    message_type TEXT DEFAULT 'text' CHECK(message_type IN ('text', 'quick_suggestion', 'command', 'report_step')),
    context TEXT,
    metadata TEXT,
    is_ai BOOLEAN DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

-- Chat Reports table
CREATE TABLE IF NOT EXISTS chat_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    report_data TEXT NOT NULL,
    item_id INTEGER,
    status TEXT DEFAULT 'in_progress' CHECK(status IN ('in_progress', 'completed', 'cancelled')),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (item_id) REFERENCES items(id) ON DELETE SET NULL
);

-- Notifications table
CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    message TEXT NOT NULL,
    type TEXT DEFAULT 'info' CHECK(type IN ('info', 'success', 'warning', 'danger', 'match')),
    is_read BOOLEAN DEFAULT 0,
    link TEXT,
    metadata TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

-- Location hotspots
CREATE TABLE IF NOT EXISTS location_hotspots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    location TEXT NOT NULL,
    item_type TEXT NOT NULL,
    count INTEGER DEFAULT 1,
    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(location, item_type)
);

-- Admin actions audit log
CREATE TABLE IF NOT EXISTS admin_actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    admin_id INTEGER NOT NULL,
    action_type TEXT NOT NULL,
    target_user_id INTEGER,
    details TEXT,
    ip_address TEXT,
    user_agent TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (admin_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (target_user_id) REFERENCES users(id) ON DELETE SET NULL
);

-- Chat statistics
CREATE TABLE IF NOT EXISTS chat_stats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    total_messages INTEGER DEFAULT 0,
    reports_started INTEGER DEFAULT 0,
    reports_completed INTEGER DEFAULT 0,
    last_active TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

-- Audit log for all actions
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    action TEXT NOT NULL,
    details TEXT,
    ip_address TEXT,
    user_agent TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
);

-- System settings (for future use)
CREATE TABLE IF NOT EXISTS system_settings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    setting_key TEXT UNIQUE NOT NULL,
    setting_value TEXT,
    description TEXT,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for performance
CREATE INDEX IF NOT EXISTS idx_items_user_id ON items(user_id);
CREATE INDEX IF NOT EXISTS idx_items_item_type ON items(item_type);
CREATE INDEX IF NOT EXISTS idx_items_status ON items(status);
CREATE INDEX IF NOT EXISTS idx_items_category ON items(item_category);
CREATE INDEX IF NOT EXISTS idx_items_location ON items(location);
CREATE INDEX IF NOT EXISTS idx_items_date ON items(date_lost_found);
CREATE INDEX IF NOT EXISTS idx_items_source ON items(source);
CREATE INDEX IF NOT EXISTS idx_matches_lost ON matches(lost_item_id);
CREATE INDEX IF NOT EXISTS idx_matches_found ON matches(found_item_id);
CREATE INDEX IF NOT EXISTS idx_matches_status ON matches(status);
CREATE INDEX IF NOT EXISTS idx_claims_item_id ON claims(item_id);
CREATE INDEX IF NOT EXISTS idx_claims_status ON claims(status);
CREATE INDEX IF NOT EXISTS idx_notifications_user ON notifications(user_id, is_read, created_at);
CREATE INDEX IF NOT EXISTS idx_chat_user ON chat_history(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_chat_reports_user ON chat_reports(user_id, status);
CREATE INDEX IF NOT EXISTS idx_chat_stats_user ON chat_stats(user_id);
CREATE INDEX IF NOT EXISTS idx_users_banned ON users(is_banned, role);
CREATE INDEX IF NOT EXISTS idx_admin_actions_admin ON admin_actions(admin_id, created_at);
CREATE INDEX IF NOT EXISTS idx_admin_actions_target ON admin_actions(target_user_id);

-- Triggers
-- Update items timestamp
CREATE TRIGGER IF NOT EXISTS update_items_timestamp
AFTER UPDATE ON items
BEGIN
    UPDATE items SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;
END;

-- Update chat stats
CREATE TRIGGER IF NOT EXISTS update_chat_stats
AFTER INSERT ON chat_history
BEGIN
    INSERT OR REPLACE INTO chat_stats (user_id, total_messages, last_active)
    VALUES (
        NEW.user_id,
        COALESCE((SELECT total_messages FROM chat_stats WHERE user_id = NEW.user_id), 0) + 1,
        CURRENT_TIMESTAMP
    );
END;

-- Update report stats
CREATE TRIGGER IF NOT EXISTS update_report_stats
AFTER UPDATE ON chat_reports
WHEN NEW.status = 'completed' AND OLD.status != 'completed'
BEGIN
    UPDATE chat_stats
    SET reports_completed = reports_completed + 1
    WHERE user_id = NEW.user_id;
END;

-- Log user bans
CREATE TRIGGER IF NOT EXISTS log_user_ban
AFTER UPDATE OF is_banned ON users
WHEN NEW.is_banned = 1 AND OLD.is_banned = 0
BEGIN
    INSERT INTO admin_actions (admin_id, action_type, target_user_id, details, created_at)
    VALUES (
        (SELECT id FROM users WHERE role = 'admin' ORDER BY id LIMIT 1),
        'user_banned',
        NEW.id,
        json_object('username', NEW.username, 'reason', NEW.ban_reason),
        CURRENT_TIMESTAMP
    );
END;

-- Log user deletion
CREATE TRIGGER IF NOT EXISTS log_user_deletion
AFTER DELETE ON users
BEGIN
    INSERT INTO audit_log (action, details, created_at)
    VALUES (
        'user_deleted',
        json_object('username', OLD.username, 'email', OLD.email, 'role', OLD.role),
        CURRENT_TIMESTAMP
    );
END;

-- Cascade delete user data
CREATE TRIGGER IF NOT EXISTS cascade_delete_user
AFTER DELETE ON users
BEGIN
    -- Delete user's items
    DELETE FROM items WHERE user_id = OLD.id;
    -- Delete user's claims where they are claimant
    DELETE FROM claims WHERE claimant_id = OLD.id;
    -- Delete user's notifications
    DELETE FROM notifications WHERE user_id = OLD.id;
    -- Delete user's chat history
    DELETE FROM chat_history WHERE user_id = OLD.id;
    -- Delete user's chat stats
    DELETE FROM chat_stats WHERE user_id = OLD.id;
    -- Delete user's chat reports
    DELETE FROM chat_reports WHERE user_id = OLD.id;
    -- Update claims reviewed by this user
    UPDATE claims SET reviewed_by = NULL WHERE reviewed_by = OLD.id;
END;

-- Insert default categories
INSERT OR IGNORE INTO location_hotspots (location, item_type, count) VALUES
('Library', 'lost', 1),
('Cafeteria', 'found', 1),
('Hostel', 'lost', 1),
('Sports Complex', 'found', 1),
('Admin Building', 'lost', 1);

-- Insert default chat stats for existing users
INSERT OR IGNORE INTO chat_stats (user_id, total_messages, reports_started, reports_completed)
SELECT id, 0, 0, 0 FROM users;

-- Insert system settings
INSERT OR IGNORE INTO system_settings (setting_key, setting_value, description) VALUES
('site_name', 'Campus Recovery Network', 'Website name'),
('site_description', 'AI-powered lost and found system', 'Website description'),
('contact_email', 'support@lostfound.com', 'Contact email'),
('max_file_size', '16', 'Maximum file upload size in MB'),
('items_per_page', '20', 'Items per page in listings'),
('auto_match_enabled', '1', 'Enable automatic AI matching'),
('ban_duration_days', '30', 'Default ban duration in days');