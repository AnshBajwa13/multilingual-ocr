#!/usr/bin/env python3
"""
Safe Training Monitor for Overnight Punjabi CRNN Training
Includes thermal monitoring, auto-checkpointing, and safety protocols
"""

import psutil
import time
import json
import logging
from datetime import datetime
from pathlib import Path
import subprocess
import sys

class SafeTrainingMonitor:
    def __init__(self, max_temp=85, checkpoint_interval=3600):
        """
        Initialize training safety monitor
        
        Args:
            max_temp: Maximum safe CPU temperature (°C)
            checkpoint_interval: Checkpoint save interval (seconds)
        """
        self.max_temp = max_temp
        self.checkpoint_interval = checkpoint_interval
        self.start_time = time.time()
        self.last_checkpoint = time.time()
        
        # Setup logging
        self.setup_logging()
        
        # System info
        self.log_system_info()
        
    def setup_logging(self):
        """Setup training monitoring log"""
        log_file = Path("../logs/training_monitor.log")
        log_file.parent.mkdir(exist_ok=True)
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def log_system_info(self):
        """Log initial system information"""
        try:
            battery = psutil.sensors_battery()
            self.logger.info("🖥️  SYSTEM INFORMATION")
            self.logger.info(f"CPU Cores: {psutil.cpu_count()} physical, {psutil.cpu_count(logical=False)} logical")
            self.logger.info(f"RAM: {psutil.virtual_memory().total // (1024**3)} GB")
            self.logger.info(f"Battery: {'Yes' if battery else 'No'} ({'Charging' if battery and battery.power_plugged else 'Not charging'})")
            self.logger.info(f"Max safe temperature: {self.max_temp}°C")
            
        except Exception as e:
            self.logger.warning(f"Could not get full system info: {e}")
    
    def get_cpu_temperature(self):
        """Get CPU temperature (cross-platform)"""
        try:
            # Try Windows method first
            if sys.platform == "win32":
                # Use PowerShell to get temperature
                cmd = 'powershell "Get-WmiObject -Namespace root/OpenHardwareMonitor -Class Sensor | Where-Object {$_.SensorType -eq \'Temperature\' -and $_.Name -like \'*CPU*\'} | Select-Object Value"'
                result = subprocess.run(cmd, capture_output=True, text=True, shell=True)
                
                if result.returncode == 0 and result.stdout:
                    lines = result.stdout.strip().split('\n')
                    for line in lines:
                        if line.strip() and line.strip() != 'Value' and line.strip() != '-----':
                            try:
                                return float(line.strip())
                            except ValueError:
                                continue
                
                # Fallback: estimate from CPU usage (rough approximation)
                cpu_percent = psutil.cpu_percent(interval=1)
                estimated_temp = 30 + (cpu_percent * 0.6)  # Rough estimation
                return estimated_temp
                
            # Linux method
            elif sys.platform.startswith("linux"):
                temps = psutil.sensors_temperatures()
                if 'coretemp' in temps:
                    return temps['coretemp'][0].current
                elif 'cpu_thermal' in temps:
                    return temps['cpu_thermal'][0].current
                    
        except Exception as e:
            self.logger.warning(f"Temperature monitoring failed: {e}")
            
        return None
    
    def check_system_health(self):
        """Check system health and return status"""
        try:
            # CPU metrics
            cpu_percent = psutil.cpu_percent(interval=1)
            cpu_temp = self.get_cpu_temperature()
            
            # Memory metrics
            memory = psutil.virtual_memory()
            memory_percent = memory.percent
            
            # Battery metrics
            battery = psutil.sensors_battery()
            battery_percent = battery.percent if battery else None
            is_charging = battery.power_plugged if battery else True
            
            # Disk metrics
            disk = psutil.disk_usage('/')
            disk_percent = disk.percent
            
            status = {
                'timestamp': datetime.now().isoformat(),
                'cpu_percent': cpu_percent,
                'cpu_temp': cpu_temp,
                'memory_percent': memory_percent,
                'battery_percent': battery_percent,
                'is_charging': is_charging,
                'disk_percent': disk_percent,
                'safe': True,
                'warnings': []
            }
            
            # Safety checks
            if cpu_temp and cpu_temp > self.max_temp:
                status['safe'] = False
                status['warnings'].append(f"CPU temperature {cpu_temp:.1f}°C exceeds safe limit {self.max_temp}°C")
            
            if memory_percent > 95:
                status['warnings'].append(f"Memory usage high: {memory_percent:.1f}%")
            
            if battery_percent and battery_percent < 20 and not is_charging:
                status['warnings'].append(f"Battery low: {battery_percent}% and not charging")
            
            if disk_percent > 90:
                status['warnings'].append(f"Disk space low: {disk_percent}%")
            
            return status
            
        except Exception as e:
            self.logger.error(f"Health check failed: {e}")
            return {'safe': False, 'warnings': [f"Monitoring error: {e}"]}
    
    def log_status(self, status):
        """Log current system status"""
        elapsed = time.time() - self.start_time
        elapsed_hours = elapsed / 3600
        
        self.logger.info(f"⏱️  Training time: {elapsed_hours:.1f}h | "
                        f"CPU: {status['cpu_percent']:.1f}% | "
                        f"Temp: {status['cpu_temp']:.1f}°C | "
                        f"RAM: {status['memory_percent']:.1f}% | "
                        f"Battery: {status['battery_percent']}%")
        
        for warning in status['warnings']:
            self.logger.warning(f"⚠️  {warning}")
    
    def should_checkpoint(self):
        """Check if it's time to save checkpoint"""
        return time.time() - self.last_checkpoint > self.checkpoint_interval
    
    def checkpoint_saved(self):
        """Mark that checkpoint was saved"""
        self.last_checkpoint = time.time()
        self.logger.info("💾 Checkpoint saved")

def optimize_power_settings():
    """Optimize Windows power settings for training"""
    try:
        # Set high performance power plan
        subprocess.run("powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c", shell=True, check=True)
        
        # Prevent sleep
        subprocess.run("powercfg /change standby-timeout-ac 0", shell=True, check=True)
        subprocess.run("powercfg /change standby-timeout-dc 0", shell=True, check=True)
        
        # Turn off monitor after 15 minutes
        subprocess.run("powercfg /change monitor-timeout-ac 15", shell=True, check=True)
        
        print("✅ Power settings optimized for training")
        
    except Exception as e:
        print(f"⚠️  Could not optimize power settings: {e}")

def main():
    """Test the monitoring system"""
    print("🔍 Testing training monitor...")
    
    # Optimize power settings
    optimize_power_settings()
    
    # Test monitoring for 30 seconds
    monitor = SafeTrainingMonitor(max_temp=85)
    
    for i in range(6):  # 6 checks over 30 seconds
        status = monitor.check_system_health()
        monitor.log_status(status)
        
        if not status['safe']:
            print("❌ SAFETY CHECK FAILED!")
            for warning in status['warnings']:
                print(f"   {warning}")
            return False
        
        time.sleep(5)
    
    print("✅ Monitoring system working correctly")
    print("🚀 Ready for safe overnight training!")
    return True

if __name__ == "__main__":
    main()