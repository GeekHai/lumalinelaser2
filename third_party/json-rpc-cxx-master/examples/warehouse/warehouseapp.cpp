#include "warehouseapp.hpp"
#include <jsonrpccxx/common.hpp>

using namespace jsonrpccxx;

//AddProduct 先用 find 检查重复 ID，再通过 products[p.id] = p 保存副本。
bool WarehouseServer::AddProduct(const Product &p) {
  if (products.find(p.id) != products.end())
    return false;
  products[p.id] = p;
  return true;
}

//GetProduct 在商品不存在时抛出自定义错误码 -33000。
//JsonRpc2Server 会捕获这个异常并生成 JSON-RPC 的 error 对象，客户端再把该对象恢复成 JsonRpcException。
const Product& WarehouseServer::GetProduct(const std::string &id) {
  if (products.find(id) == products.end())
    throw JsonRpcException(-33000, "No product listed for id: " + id);
  return products[id];
}
//AllProducts 遍历 map，把每个 Product 复制进 vector。返回顺序是 std::map 的键顺序，不是添加时间顺序。
std::vector<Product> WarehouseServer::AllProducts() {
  std::vector<Product> result;
  for (const auto &p : products)
    result.push_back(p.second);
  return result;
}
