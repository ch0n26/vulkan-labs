#version 450

layout(location = 0) in vec3 fragColor;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec3 fragWorldPos;
layout(location = 3) in vec2 fragTexCoord;

layout(location = 0) out vec4 outColor;

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    vec3 camera_position;
    vec3 directional_light_direction;
    vec3 directional_light_color;
    vec3 ambient_light;
    float _pad3;
    uint point_light_count;
    uint spot_light_count;
    mat4 light_view_projection;
} scene_uniforms;

layout(std140, set = 1, binding = 0) uniform ModelUniform {
    mat4 model;
    vec3 albedo;
    vec3 specular;
    float alpha;
} model_uniforms;

struct PointLight { vec3 position; vec3 color; };
struct Spotlight {
    vec3 position; vec3 color; vec3 direction;
    float inner_angle; float outer_angle;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights { PointLight point_lights[]; };
layout(std430, set = 0, binding = 2) readonly buffer Spotlights   { Spotlight  spot_lights[];  };

layout(set = 2, binding = 0) uniform sampler2D albedoTextures[2];
layout(set = 2, binding = 1) uniform sampler2D specularTextures[2];
layout(set = 2, binding = 2) uniform sampler2D emissiveTextures[2];

layout(set = 3, binding = 0) uniform sampler2DShadow shadowMap;

layout(push_constant) uniform PushConstants {
    int albedoIndex;
    int specularIndex;
    int emissiveIndex;
    int useNontrivialSampling;
    float time;
    int receiveShadows;
} pc;

float sampleShadow(vec3 worldPos)
{
    vec4 lightSpacePos =
        scene_uniforms.light_view_projection * vec4(worldPos, 1.0);

    vec3 projCoords = lightSpacePos.xyz / lightSpacePos.w;

    // В Vulkan преобразуем только X и Y.
    projCoords.xy = projCoords.xy * 0.5 + 0.5;

    if (projCoords.x < 0.0 || projCoords.x > 1.0 ||
        projCoords.y < 0.0 || projCoords.y > 1.0 ||
        projCoords.z < 0.0 || projCoords.z > 1.0)
    {
        return 1.0;
    }

    vec2 texel = 1.0 / vec2(textureSize(shadowMap, 0));
    float visibility = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            vec2 uv = projCoords.xy + vec2(x, y) * texel;
            visibility += texture(shadowMap, vec3(uv, projCoords.z - 0.00005));
        }
    }
    return visibility / 9.0;
}

void main() {
    vec2 uv = fragTexCoord;

    if (pc.useNontrivialSampling == 1) {
        uv.x += sin(uv.y * 12.0 + pc.time * 2.0) * 0.15;
        uv.y += cos(uv.x * 12.0 + pc.time * 2.0) * 0.15;
    }

    vec3 albedoTex = pc.albedoIndex == 0
        ? texture(albedoTextures[0], uv).rgb
        : texture(albedoTextures[1], uv).rgb;
    vec3 baseColor = albedoTex * model_uniforms.albedo;

    vec3 specTex = vec3(1.0);
    if (pc.specularIndex >= 0)
        specTex = texture(specularTextures[0], uv).rgb;

    vec3 emissive = vec3(0.0);
    if (pc.emissiveIndex >= 0)
        emissive = texture(emissiveTextures[0], uv).rgb;

    vec3 N = normalize(fragNormal);
    vec3 V = normalize(scene_uniforms.camera_position - fragWorldPos);

    vec3 ambient = scene_uniforms.ambient_light * baseColor;
    vec3 diffuseSum = vec3(0.0);
    vec3 specularSum = vec3(0.0);

    {
        vec3 L = normalize(-scene_uniforms.directional_light_direction);
        float NdotL = max(dot(N, L), 0.0);
        vec3 H = normalize(L + V);
        float NdotH = max(dot(N, H), 0.0);
        float spec = (NdotL > 0.0) ? pow(NdotH, max(model_uniforms.alpha, 1.0)) : 0.0;
        float shadowFactor = 1.0;
        if (pc.receiveShadows != 0 && NdotL > 0.0) {
            shadowFactor = sampleShadow(fragWorldPos);
        }
        diffuseSum  += scene_uniforms.directional_light_color * NdotL * shadowFactor * baseColor;
        specularSum += scene_uniforms.directional_light_color * spec * shadowFactor * model_uniforms.specular * specTex;
    }

    for (uint i = 0u; i < scene_uniforms.point_light_count; ++i) {
        PointLight pl = point_lights[i];
        vec3 delta = pl.position - fragWorldPos;
        float dist = length(delta);
        vec3 L = delta / max(dist, 1e-4);
        float attenuation = 1.0 / max(dist * dist, 1e-4);
        float NdotL = max(dot(N, L), 0.0);
        vec3 H = normalize(L + V);
        float NdotH = max(dot(N, H), 0.0);
        float spec = (NdotL > 0.0) ? pow(NdotH, max(model_uniforms.alpha, 1.0)) : 0.0;
        diffuseSum  += attenuation * pl.color * NdotL * baseColor;
        specularSum += attenuation * pl.color * spec * model_uniforms.specular * specTex;
    }

    for (uint i = 0u; i < scene_uniforms.spot_light_count; ++i) {
        Spotlight sl = spot_lights[i];
        vec3 delta = sl.position - fragWorldPos;
        float dist = length(delta);
        vec3 L = delta / max(dist, 1e-4);
        float cosTheta = dot(normalize(sl.direction), -L);
        float innerCos = cos(radians(sl.inner_angle));
        float outerCos = cos(radians(sl.outer_angle));
        float spotFactor = clamp((cosTheta - outerCos) / max(innerCos - outerCos, 1e-5), 0.0, 1.0);
        float attenuation = spotFactor / max(dist * dist, 1e-4);
        float NdotL = max(dot(N, L), 0.0);
        vec3 H = normalize(L + V);
        float NdotH = max(dot(N, H), 0.0);
        float spec = (NdotL > 0.0) ? pow(NdotH, max(model_uniforms.alpha, 1.0)) : 0.0;
        diffuseSum  += attenuation * sl.color * NdotL * baseColor;
        specularSum += attenuation * sl.color * spec * model_uniforms.specular * specTex;
    }

    vec3 finalColor = ambient + diffuseSum + specularSum + emissive;
    outColor = vec4(finalColor, 1.0);
}
