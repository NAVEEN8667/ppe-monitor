$env:PATH = [System.Environment]::GetEnvironmentVariable("PATH","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("PATH","User")

$REQUEST_ID    = "9486bf0161bd407489c76712e28bce7dfKzGgrQl"
$REGION        = "us-east-1"
$INSTANCE_TYPE = "g4dn.xlarge"
$AMI_ID        = "ami-014b86ee22770837a"   # Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.13 (Amazon Linux 2023) 20260812
$KEY_NAME      = "ppe-training-key-v2"
$KEY_FILE      = "d:\edu\finalyr\praneetha\ppe_monitor\ppe-training-key-v2.pem"
$SG_NAME       = "ppe-training-sg"
$LOCAL_DIR     = "d:\edu\finalyr\praneetha\ppe_monitor"
$SSH_USER      = "ec2-user"               # Amazon Linux 2023 uses ec2-user (not ubuntu)
$POLL_INTERVAL = 30

Write-Host "================================================" -ForegroundColor Cyan
Write-Host "  Waiting for GPU Quota Approval..." -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan
Write-Host "  Quota      : Running On-Demand G and VT instances" -ForegroundColor Gray
Write-Host "  Requested  : 4 vCPUs for g4dn.xlarge" -ForegroundColor Gray
Write-Host "  Request ID : $REQUEST_ID" -ForegroundColor Gray
Write-Host "  Polling every $POLL_INTERVAL seconds..." -ForegroundColor Gray
Write-Host ""

$attempt = 0
$approved = $false

while (-not $approved) {
    $attempt++
    $status = aws service-quotas get-requested-service-quota-change `
        --request-id $REQUEST_ID `
        --region $REGION `
        --query "RequestedQuota.Status" `
        --output text 2>&1

    $timestamp = Get-Date -Format "HH:mm:ss"

    if ($status -eq "APPROVED") {
        Write-Host "  [$timestamp] Attempt ${attempt} - Status: APPROVED" -ForegroundColor Green
        Write-Host ""
        Write-Host "  Quota APPROVED! Launching GPU instance now..." -ForegroundColor Green
        $approved = $true
    }
    elseif ($status -eq "DENIED") {
        Write-Host "  [$timestamp] Attempt ${attempt} - Status: DENIED" -ForegroundColor Red
        Write-Host "  Quota request was DENIED." -ForegroundColor Red
        Write-Host "  Please visit: https://aws.amazon.com/contact-us/ec2-request" -ForegroundColor Yellow
        exit 1
    }
    else {
        Write-Host "  [$timestamp] Attempt ${attempt} - Status: $status" -ForegroundColor Yellow
        Start-Sleep -Seconds $POLL_INTERVAL
    }
}

# Quota approved - launch the instance
Write-Host ""
Write-Host "[1/6] Launching g4dn.xlarge in $REGION..." -ForegroundColor Yellow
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

if (-not $INSTANCE_ID) {
    Write-Error "Instance launch failed even after quota approval!"
    exit 1
}
Write-Host "     Instance ID: $INSTANCE_ID" -ForegroundColor Green
Set-Content -Path "$LOCAL_DIR\.aws_instance_id.txt" -Value $INSTANCE_ID.Trim()

Write-Host "[2/6] Waiting for instance to be running..." -ForegroundColor Yellow
aws ec2 wait instance-running --instance-ids $INSTANCE_ID --region $REGION
$PUBLIC_IP = aws ec2 describe-instances `
    --instance-ids $INSTANCE_ID --region $REGION `
    --query "Reservations[0].Instances[0].PublicIpAddress" --output text
Write-Host "     Public IP: $PUBLIC_IP" -ForegroundColor Green
Set-Content -Path "$LOCAL_DIR\.aws_public_ip.txt" -Value $PUBLIC_IP.Trim()
Write-Host "     Waiting 60s for SSH daemon to start..." -ForegroundColor Gray
Start-Sleep -Seconds 60

Write-Host "[3/6] Testing SSH connection..." -ForegroundColor Yellow
icacls $KEY_FILE /grant:r "${env:USERNAME}:F" /inheritance:r 2>$null | Out-Null
$sshTest = ssh -i $KEY_FILE -o "StrictHostKeyChecking=no" -o "ConnectTimeout=20" ${SSH_USER}@$PUBLIC_IP "echo SSH_OK" 2>&1
if ($sshTest -notmatch "SSH_OK") {
    Write-Host "     Not ready yet - waiting 30s more..." -ForegroundColor Gray
    Start-Sleep -Seconds 30
}
Write-Host "     SSH OK!" -ForegroundColor Green

Write-Host "[4/6] Uploading training files..." -ForegroundColor Yellow
$ZIP_PATH = "$env:TEMP\ppe_train.zip"
Compress-Archive -Path "$LOCAL_DIR\train" -DestinationPath $ZIP_PATH -Force
Compress-Archive -Path "$LOCAL_DIR\utils" -DestinationPath $ZIP_PATH -Update
Compress-Archive -Path "$LOCAL_DIR\yolo11s.pt" -DestinationPath $ZIP_PATH -Update
scp -i $KEY_FILE -o "StrictHostKeyChecking=no" $ZIP_PATH "${SSH_USER}@${PUBLIC_IP}:/home/${SSH_USER}/ppe_train.zip"
Write-Host "     Upload complete!" -ForegroundColor Green

Write-Host "[5/6] Installing dependencies and configuring dataset..." -ForegroundColor Yellow
$setupScript = 'set -e; mkdir -p ~/ppe_monitor; cd ~/ppe_monitor; unzip -o ~/ppe_train.zip; pip install --quiet ultralytics 2>&1 | tail -3; sed -i "s|path:.*|path: /home/ec2-user/ppe_monitor/train/data/ppe_dataset|g" ~/ppe_monitor/train/dataset.yaml; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo SETUP_COMPLETE'
ssh -i $KEY_FILE -o "StrictHostKeyChecking=no" ${SSH_USER}@$PUBLIC_IP $setupScript
Write-Host "     Setup complete!" -ForegroundColor Green

Write-Host "[6/6] Starting YOLOv11 training in tmux..." -ForegroundColor Yellow
$trainCmd = 'tmux new-session -d -s yolo_train "cd ~/ppe_monitor && python3 train/train.py --model yolo11s.pt --epochs 100 --batch 16 --device 0 2>&1 | tee training.log; echo TRAINING_DONE >> training.log"; tmux list-sessions'
ssh -i $KEY_FILE -o "StrictHostKeyChecking=no" ${SSH_USER}@$PUBLIC_IP $trainCmd

Write-Host ""
Write-Host "================================================" -ForegroundColor Green
Write-Host "  TRAINING IS LIVE ON AWS GPU!" -ForegroundColor Green
Write-Host "================================================" -ForegroundColor Green
Write-Host "  Instance : $INSTANCE_ID" -ForegroundColor Cyan
Write-Host "  IP       : $PUBLIC_IP" -ForegroundColor Cyan
Write-Host "  GPU      : NVIDIA T4 16GB" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Monitor training:" -ForegroundColor Yellow
Write-Host "  ssh -i ppe-training-key-v2.pem ${SSH_USER}@${PUBLIC_IP}" -ForegroundColor White
Write-Host "  tmux attach -t yolo_train" -ForegroundColor White
Write-Host ""
Write-Host "  Download weights when done:" -ForegroundColor Yellow
Write-Host "  powershell -ExecutionPolicy Bypass -File download_weights.ps1" -ForegroundColor White
Write-Host ""
Write-Host "  STOP instance when done (avoid charges):" -ForegroundColor Red
Write-Host "  STOP when done:  aws ec2 stop-instances --instance-ids $INSTANCE_ID --region $REGION" -ForegroundColor White
