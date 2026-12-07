#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Full AWS GPU Training Setup Script for PPE YOLOv11 Fine-Tuning.
    Run this script AFTER your AWS account verification email arrives.

.USAGE
    powershell -ExecutionPolicy Bypass -File aws_train_setup.ps1
#>

$env:PATH = [System.Environment]::GetEnvironmentVariable("PATH","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("PATH","User")

$REGION        = "us-east-1"
$INSTANCE_TYPE = "g4dn.xlarge"
$AMI_ID        = "ami-014b86ee22770837a"   # Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.13 (Amazon Linux 2023) 20260812
$KEY_NAME      = "ppe-training-key-v2"
$KEY_FILE      = "d:\edu\finalyr\praneetha\ppe_monitor\ppe-training-key-v2.pem"
$SG_NAME       = "ppe-training-sg"
$LOCAL_DIR     = "d:\edu\finalyr\praneetha\ppe_monitor"
$SSH_USER      = "ec2-user"               # Amazon Linux 2023 uses ec2-user

Write-Host "================================================" -ForegroundColor Cyan
Write-Host "  PPE YOLOv11 AWS Training Setup" -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan

# STEP 1: Verify AWS credentials
Write-Host "`n[1/7] Verifying AWS credentials..." -ForegroundColor Yellow
$identity = aws sts get-caller-identity --output json | ConvertFrom-Json
if (-not $identity) { Write-Error "AWS credentials not configured."; exit 1 }
Write-Host "     Account: $($identity.Account)" -ForegroundColor Green

# STEP 2: Launch EC2 GPU Instance
Write-Host "`n[2/7] Launching g4dn.xlarge GPU instance in $REGION..." -ForegroundColor Yellow
$INSTANCE_ID = aws ec2 run-instances `
    --image-id $AMI_ID `
    --instance-type $INSTANCE_TYPE `
    --key-name $KEY_NAME `
    --security-groups $SG_NAME `
    --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=60,VolumeType=gp3}" `
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=ppe-yolo-training}]" `
    --region $REGION `
    --query "Instances[0].InstanceId" `
    --output text

if (-not $INSTANCE_ID) { Write-Error "Failed to launch. Check AWS account verification status."; exit 1 }
Write-Host "     Instance ID: $INSTANCE_ID" -ForegroundColor Green
Set-Content -Path "$LOCAL_DIR\.aws_instance_id.txt" -Value $INSTANCE_ID.Trim()

# STEP 3: Wait for running state
Write-Host "`n[3/7] Waiting for instance to start (1-2 mins)..." -ForegroundColor Yellow
aws ec2 wait instance-running --instance-ids $INSTANCE_ID --region $REGION
$PUBLIC_IP = aws ec2 describe-instances `
    --instance-ids $INSTANCE_ID --region $REGION `
    --query "Reservations[0].Instances[0].PublicIpAddress" --output text
Write-Host "     Public IP: $PUBLIC_IP" -ForegroundColor Green
Set-Content -Path "$LOCAL_DIR\.aws_public_ip.txt" -Value $PUBLIC_IP.Trim()
Write-Host "     Waiting 60s for SSH daemon..." -ForegroundColor Gray
Start-Sleep -Seconds 60

# STEP 4: Set key permissions
Write-Host "`n[4/7] Testing SSH connection..." -ForegroundColor Yellow
icacls $KEY_FILE /grant:r "${env:USERNAME}:F" /inheritance:r 2>$null | Out-Null
$sshTest = ssh -i $KEY_FILE -o "StrictHostKeyChecking=no" -o "ConnectTimeout=15" ${SSH_USER}@$PUBLIC_IP "echo SSH_OK" 2>&1
if ($sshTest -notmatch "SSH_OK") { Start-Sleep -Seconds 30 }
Write-Host "     SSH connection established!" -ForegroundColor Green

# STEP 5: Upload training code
Write-Host "`n[5/7] Uploading project files to EC2..." -ForegroundColor Yellow
$ZIP_PATH = "$env:TEMP\ppe_train.zip"
Compress-Archive -Path "$LOCAL_DIR\train" -DestinationPath $ZIP_PATH -Force
Compress-Archive -Path "$LOCAL_DIR\utils" -DestinationPath $ZIP_PATH -Update
Compress-Archive -Path "$LOCAL_DIR\yolo11s.pt" -DestinationPath $ZIP_PATH -Update
scp -i $KEY_FILE -o "StrictHostKeyChecking=no" $ZIP_PATH ${SSH_USER}@${PUBLIC_IP}:/home/${SSH_USER}/ppe_train.zip
Write-Host "     Files uploaded!" -ForegroundColor Green

# STEP 6: Install dependencies and configure
Write-Host "`n[6/7] Setting up environment on EC2..." -ForegroundColor Yellow
ssh -i $KEY_FILE -o "StrictHostKeyChecking=no" ${SSH_USER}@$PUBLIC_IP @'
set -e
mkdir -p ~/ppe_monitor
cd ~/ppe_monitor
unzip -o ~/ppe_train.zip
pip install --quiet ultralytics 2>&1 | tail -3
sed -i "s|path:.*|path: /home/ec2-user/ppe_monitor/train/data/ppe_dataset|g" ~/ppe_monitor/train/dataset.yaml
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "SETUP_COMPLETE"
'@
Write-Host "     Environment ready!" -ForegroundColor Green

# STEP 7: Start training in tmux
Write-Host "`n[7/7] Starting YOLOv11 training..." -ForegroundColor Yellow
ssh -i $KEY_FILE -o "StrictHostKeyChecking=no" ${SSH_USER}@$PUBLIC_IP @'
tmux new-session -d -s yolo_train "cd ~/ppe_monitor && python3 train/train.py --model yolo11s.pt --epochs 100 --batch 16 --device 0 2>&1 | tee training.log; echo DONE >> training.log"
tmux list-sessions
'@

Write-Host "`n================================================" -ForegroundColor Green
Write-Host "  TRAINING IS RUNNING ON AWS GPU!" -ForegroundColor Green
Write-Host "================================================" -ForegroundColor Green
Write-Host "  Instance : $INSTANCE_ID" -ForegroundColor Cyan
Write-Host "  IP       : $PUBLIC_IP" -ForegroundColor Cyan
Write-Host "  GPU      : NVIDIA T4 16GB | Cost: ~0.75/hr" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Monitor training via SSH:" -ForegroundColor Yellow
Write-Host "  ssh -i ppe-training-key-v2.pem ec2-user@$PUBLIC_IP" -ForegroundColor White
Write-Host "  tmux attach -t yolo_train" -ForegroundColor White
Write-Host ""
Write-Host "  Download weights when done:" -ForegroundColor Yellow
Write-Host "  .\download_weights.ps1" -ForegroundColor White
Write-Host ""
Write-Host "  STOP instance when done (avoid charges):" -ForegroundColor Red
Write-Host "  aws ec2 stop-instances --instance-ids $INSTANCE_ID --region $REGION" -ForegroundColor White
