// Hạ tầng của chatbot trên Azure Container Apps. Xoá resource group là xoá sạch.
// Triển khai: az deployment group create -g hcmus-chatbot-rg -f infra/main.bicep -p <file tham số>
// File tham số chứa khóa bí mật nên không được đưa lên git.

param location string = resourceGroup().location

@description('Mã commit dùng làm tag của hai image trên GHCR.')
param imageTag string

param imagePrefix string = 'ghcr.io/tuan0306/hcmus-handbook-chatbot'

@description('Biến môi trường bí mật của backend, ví dụ { GROQ_API_KEY: "..." }.')
@secure()
param backendSecrets object

@description('Nội dung file service account của Firestore.')
@secure()
param firestoreCredentials string

param alertEmail string

@description('Danh tính mà GitHub cấp cho workflow chạy trên nhánh main. Pull request có danh tính khác nên không deploy được.')
param githubSubject string = 'repo:tuan0306@185111347/hcmus-handbook-chatbot@1326500577:ref:refs/heads/main'

@description('Ngày đầu của quý bắt đầu theo dõi chi phí.')
param budgetStartDate string = '2027-01-01'

var backendImage = '${imagePrefix}-backend:${imageTag}'

// Tên secret của Azure chỉ nhận chữ thường và dấu gạch ngang.
var secretEnv = [for item in items(backendSecrets): {
  name: item.key
  secretRef: toLower(replace(item.key, '_', '-'))
}]
var envSecrets = [for item in items(backendSecrets): {
  name: toLower(replace(item.key, '_', '-'))
  value: item.value
}]
var firestoreSecret = {
  name: 'firestore-credentials'
  value: firestoreCredentials
}

// Đúng đường dẫn conversation.firestore_credentials_path trong config.yaml.
var firestoreVolume = {
  name: 'firestore'
  storageType: 'Secret'
  secrets: [
    {
      secretRef: 'firestore-credentials'
      path: 'hcmus-handbook-chatbot.json'
    }
  ]
}
var firestoreMount = {
  volumeName: 'firestore'
  mountPath: '/app/backend/secrets'
}

// Không gắn Log Analytics để khỏi tốn tiền; xem log trực tiếp bằng: az containerapp logs show
resource environment 'Microsoft.App/managedEnvironments@2026-07-01' = {
  name: 'hcmus-chatbot-env'
  location: location
  properties: {
    // Không ghi rõ thì Azure tạo loại Express, vốn chỉ cho một container và không chạy được job.
    environmentMode: 'WorkloadProfiles'
    workloadProfiles: [
      {
        name: 'Consumption'
        workloadProfileType: 'Consumption'
      }
    ]
  }
}

resource app 'Microsoft.App/containerApps@2026-07-01' = {
  name: 'hcmus-chatbot'
  location: location
  properties: {
    environmentId: environment.id
    workloadProfileName: 'Consumption'
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: 8501
        allowInsecure: false
      }
      secrets: concat(envSecrets, [firestoreSecret])
    }
    template: {
      // Hai container chung mạng: frontend gọi backend qua localhost, và cổng 8000 không có đường vào từ Internet.
      containers: [
        {
          name: 'frontend'
          image: '${imagePrefix}-frontend:${imageTag}'
          resources: {
            cpu: json('0.2')
            memory: '0.3Gi'
          }
          env: [
            {
              // Dải mạng nội bộ của proxy Azure. Đừng đặt "*": khi đó người dùng tự giả được IP.
              name: 'FORWARDED_ALLOW_IPS'
              value: '10.0.0.0/8,100.64.0.0/10,172.16.0.0/12'
            }
          ]
          probes: [
            {
              type: 'Startup'
              tcpSocket: {
                port: 8501
              }
              periodSeconds: 2
              failureThreshold: 60
            }
          ]
        }
        {
          name: 'backend'
          image: backendImage
          resources: {
            cpu: json('0.3')
            memory: '0.7Gi'
          }
          env: concat(secretEnv, [
            {
              name: 'APP_ENV'
              value: 'production'
            }
          ])
          volumeMounts: [firestoreMount]
          // Chưa sẵn sàng thì Azure chưa cho người dùng vào, tránh hỏi lúc backend còn đang khởi động.
          probes: [
            {
              type: 'Startup'
              httpGet: {
                path: '/health'
                port: 8000
              }
              periodSeconds: 2
              failureThreshold: 90
            }
            {
              type: 'Readiness'
              httpGet: {
                path: '/health'
                port: 8000
              }
              periodSeconds: 5
            }
          ]
        }
      ]
      volumes: [firestoreVolume]
      // Tối đa 1: hạn mức, khóa hội thoại và phiên Streamlit nằm trong bộ nhớ tiến trình.
      scale: {
        minReplicas: 0
        maxReplicas: 1
      }
    }
  }
}

resource cleanup 'Microsoft.App/jobs@2026-07-01' = {
  name: 'hcmus-chatbot-cleanup'
  location: location
  properties: {
    environmentId: environment.id
    workloadProfileName: 'Consumption'
    configuration: {
      triggerType: 'Schedule'
      scheduleTriggerConfig: {
        // 19:00 UTC là 2 giờ sáng Việt Nam.
        cronExpression: '0 19 * * *'
      }
      replicaTimeout: 600
      replicaRetryLimit: 1
      secrets: [firestoreSecret]
    }
    template: {
      containers: [
        {
          name: 'cleanup'
          image: backendImage
          command: [
            'python'
            'scripts/cleanup_expired.py'
          ]
          resources: {
            cpu: json('0.25')
            memory: '0.5Gi'
          }
          volumeMounts: [firestoreMount]
        }
      ]
      volumes: [firestoreVolume]
    }
  }
}

// Cho GitHub Actions cập nhật image mà không cần lưu mật khẩu Azure trên GitHub.
resource deployer 'Microsoft.ManagedIdentity/userAssignedIdentities@2024-11-30' = {
  name: 'hcmus-chatbot-github'
  location: location

  resource github 'federatedIdentityCredentials' = {
    name: 'main'
    properties: {
      issuer: 'https://token.actions.githubusercontent.com'
      audiences: ['api://AzureADTokenExchange']
      subject: githubSubject
    }
  }
}

// Container Apps Contributor, chỉ trên đúng app này.
resource deployApp 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(app.id, deployer.id)
  scope: app
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', '358470bc-b998-42bd-ab17-a7e34c199c0f')
    principalId: deployer.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

// Container Apps Jobs Contributor, chỉ trên đúng job dọn dữ liệu.
resource deployCleanup 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(cleanup.id, deployer.id)
  scope: cleanup
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', '4e3d2b60-56ae-4dc6-a233-09c8e5a82e68')
    principalId: deployer.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

// Chỉ gửi email cảnh báo, không tự tắt app.
resource budget 'Microsoft.Consumption/budgets@2023-11-01' = {
  name: 'hcmus-chatbot-budget'
  properties: {
    category: 'Cost'
    amount: 10
    timeGrain: 'Quarterly'
    timePeriod: {
      startDate: budgetStartDate
    }
    notifications: {
      half: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 50
        contactEmails: [alertEmail]
      }
      full: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 100
        contactEmails: [alertEmail]
      }
    }
  }
}

output url string = 'https://${app.properties.configuration.ingress.fqdn}'
output githubClientId string = deployer.properties.clientId
