#pragma once
#include <nlohmann/json.hpp>

//该文件定义 RPC 两端共享的数据类型，并通过 nlohmann/json 的扩展点声明序列化规则。
enum class category { order, cash_carry };

struct Product {
public:
  Product() : id(), price(), name(), cat() {}
  std::string id;
  double price;
  std::string name;
  category cat;
};

//把 category::order 映射为字符串 order，把 cash_carry 映射为 cc。
NLOHMANN_JSON_SERIALIZE_ENUM(category, {{category::order, "order"}, {category::cash_carry, "cc"}})

//	把 Product 写成包含 id、price、name、category 的 JSON 对象
inline void to_json(nlohmann::json &j, const Product &p) {
  j = nlohmann::json{{"id", p.id},
		     {"price", p.price},
		     {"name", p.name},
		     {"category", p.cat}};
 }

//	使用 at 和 get_to 从 JSON 对象恢复 Product；字段缺失或类型错误会抛异常。
inline void from_json(const nlohmann::json &j, Product &p) {
  j.at("name").get_to(p.name);
  j.at("id").get_to(p.id);
  j.at("price").get_to(p.price);
  j.at("category").get_to(p.cat);
}

//客户端参数序列化、服务端参数反序列化、服务端返回值序列化和客户端返回值反序列化都会复用这些函数。因此两端必须对字段名和枚举字符串形成一致约定。
