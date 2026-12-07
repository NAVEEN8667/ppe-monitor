#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Downloads trained YOLOv11 best.pt weights from AWS EC2 and stops the instance.
    Run this AFTER training is complete.

.USAGE
    powershell -ExecutionPolicy Bypass -File download_weights.ps1
#>

$env:PATH = [System.Environment]::GetEnvironmentVariable("PATH","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("PATH","User")

$KEY_FILE   = "d:\edu\finalyr\praneetha\ppe_monitor\ppe-training-key-v2.pem"
$LOCAL_DIR  = "d:\edu\finalyr\praneetha\ppe_monitor"
$REGION     = "us-east-1"

# Load instance info saved by aws_train_setup.ps1
$INSTANCE_ID = (Get-Content "$LOCAL_DIR\.aws_instance_id.txt" -ErrorAction SilentlyContinue).Trim()
$PUBLIC_IP   = (Get-Content "$LOCAL_DIR\.aws_public_ip.txt"   -ErrorAction SilentlyContinue).Trim()

if (-not $INSTANCE_ID -or -not $PUBLIC_IP) {
    Write-Error "Instance info not found. Make sure aws_train_setup.ps1 ran successfully."
    exit 1
}

Write-Host "================================================" -ForegroundColor Cyan
Write-Host "  Downloading YOLOv11 Weights from AWS" -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan
Write-Host "  Instance : $INSTANCE_ID" -ForegroundColor Gray
Write-Host "  IP       : $PUBLIC_IP" -ForegroundColor Gray

# Check training log tail
Write-Host "`n[1/3] Checking training status..." -ForegroundColor Yellow
ssh -i $KEY_FILE -o "StrictHostKeyChecking=no" ec2-user@$PUBLIC_IP "tail -20 /mnt/data/ppe_monitor/training.log 2>/dev/null || echo 'Log not found - training may still be running'"

# Download best.pt
Write-Host "`n[2/3] Downloading best.pt weights..." -ForegroundColor Yellow
$WEIGHTS_DIR = "$LOCAL_DIR\runs\detect\ppe_training\weights"
New-Item -ItemType Directory -Force -Path $WEIGHTS_DIR | Out-Null

scp -i $KEY_FILE -o "StrictHostKeyChecking=no" `
    ec2-user@${PUBLIC_IP}:/mnt/data/ppe_monitor/runs/detect/ppe_training*/weights/best.pt `
    "$WEIGHTS_DIR\best.pt"

if (Test-Path "$WEIGHTS_DIR\best.pt") {
    $size = [math]::Round((Get-Item "$WEIGHTS_DIR\best.pt").Length / 1MB, 2)
    Write-Host "     Downloaded: best.pt ($size MB)" -ForegroundColor Green
    Write-Host "     Saved to  : $WEIGHTS_DIR\best.pt" -ForegroundColor Green
} else {
    Write-Error "Download failed. Training may not be complete yet."
    Write-Host "  Check progress: ssh -i ppe-training-key-v2.pem ec2-user@$PUBLIC_IP"
    Write-Host "  then: tmux attach -t yolo_train"
    exit 1
}

# Stop the EC2 instance to save costs
Write-Host "`n[3/3] Stopping EC2 instance to avoid charges..." -ForegroundColor Yellow
aws ec2 stop-instances --instance-ids $INSTANCE_ID --region $REGION --output text
Write-Host "     Instance $INSTANCE_ID stopped." -ForegroundColor Green

Write-Host "`n================================================" -ForegroundColor Green
Write-Host "  SUCCESS! Model weights downloaded." -ForegroundColor Green
Write-Host "================================================" -ForegroundColor Green
Write-Host ""
Write-Host "  best.pt is now at:" -ForegroundColor Cyan
Write-Host "  $WEIGHTS_DIR\best.pt" -ForegroundColor White
Write-Host ""
Write-Host "  Launch your PPE dashboard with:" -ForegroundColor Cyan
Write-Host "  python app.py" -ForegroundColor White
Write-Host ""
Write-Host "  The app will auto-detect best.pt and use your" -ForegroundColor Gray
Write-Host "  fine-tuned model for PPE detection." -ForegroundColor Gray
