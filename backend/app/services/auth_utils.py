"""
用户认证工具 - 优先 MongoDB，不可用时降级为 JSON 文件
"""
import json
import hashlib
import os
import uuid
from typing import Optional, List, Dict
from datetime import datetime

from backend.app.core.logger import logger
from backend.app.core.paths import DATA_DIR

# ==================== 数据存储抽象 ====================

class UserStore:
    """用户存储：优先 MongoDB，降级 JSON"""

    def __init__(self):
        self._mongo = None
        self._json_path = DATA_DIR / "users.json"
        self._try_mongo()

    def _try_mongo(self):
        try:
            from pymongo import MongoClient
            import os
            url = os.getenv("MONGO_URL", "mongodb://localhost:27017")
            client = MongoClient(url, serverSelectionTimeoutMS=2000)
            client.server_info()  # 测试连接
            self._mongo = client["kb_auth"]["users"]
            logger.info("✅ 使用 MongoDB 存储用户")
        except Exception:
            self._mongo = None
            logger.info("⚠️ MongoDB 不可用，使用 JSON 文件存储用户")

    def find_user(self, username: str) -> Optional[Dict]:
        if self._mongo:
            return self._mongo.find_one({"username": username})
        return self._read_json_users().get(username)

    def create_user(self, username: str, password_hash: str) -> bool:
        if self._mongo:
            if self._mongo.find_one({"username": username}):
                return False
            self._mongo.insert_one({
                "username": username,
                "password": password_hash,
                "created_at": datetime.now().isoformat(),
            })
            return True
        users = self._read_json_users()
        if username in users:
            return False
        users[username] = {"username": username, "password": password_hash}
        self._write_json_users(users)
        return True

    def update_password(self, username: str, password_hash: str) -> bool:
        if self._mongo:
            result = self._mongo.update_one(
                {"username": username},
                {"$set": {"password": password_hash}},
            )
            return result.modified_count > 0
        users = self._read_json_users()
        if username not in users:
            return False
        users[username]["password"] = password_hash
        self._write_json_users(users)
        return True

    def _read_json_users(self) -> Dict:
        if os.path.exists(self._json_path):
            with open(self._json_path, "r") as f:
                return json.load(f)
        return {}

    def _write_json_users(self, data: Dict):
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(self._json_path, "w") as f:
            json.dump(data, f, indent=2)


# ==================== 认证逻辑 ====================

user_store = UserStore()
# 会话 token: {token: username}
sessions: Dict[str, str] = {}


def hash_password(password: str) -> str:
    """SHA256 哈希密码"""
    return hashlib.sha256(password.encode()).hexdigest()


def register(username: str, password: str) -> dict:
    """注册新用户"""
    username = username.strip()
    if not username or len(username) < 2:
        return {"ok": False, "error": "用户名至少2个字符"}
    if not password or len(password) < 4:
        return {"ok": False, "error": "密码至少4个字符"}

    if user_store.find_user(username):
        return {"ok": False, "error": "用户名已存在"}

    user_store.create_user(username, hash_password(password))
    logger.info(f"新用户注册: {username}")
    return {"ok": True, "message": "注册成功"}


def login(username: str, password: str) -> dict:
    """登录，返回 token"""
    username = username.strip()
    user = user_store.find_user(username)
    if not user:
        return {"ok": False, "error": "用户名不存在"}

    if user["password"] != hash_password(password):
        return {"ok": False, "error": "密码错误"}

    token = str(uuid.uuid4())
    sessions[token] = username
    logger.info(f"用户登录: {username}")
    return {"ok": True, "token": token, "username": username}


def check_token(token: str) -> Optional[str]:
    """验证 token，返回 username 或 None"""
    return sessions.get(token)


def logout(token: str):
    sessions.pop(token, None)


# ==================== 初始化默认账号 ====================

def init_default_user():
    """确保默认管理员账号存在"""
    if not user_store.find_user("admin"):
        user_store.create_user("admin", hash_password("admin123"))
        logger.info("已创建默认账号: admin / admin123")
